from google import genai
from google.genai import types
import logging
import os
from datetime import datetime
import time
import random
import json
import PyPDF2
import copy
import asyncio
import threading
import pymupdf
import re
from io import BytesIO
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
import logging
import yaml
from pathlib import Path
from types import SimpleNamespace as config

# Suppress noisy thought_signature warnings from google-genai
logging.getLogger("google_genai.types").setLevel(logging.ERROR)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_PRO_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("CHATGPT_API_KEY")

_MAX_API_RETRIES = 10
_MIN_REQUEST_INTERVAL_SECONDS = 0.35
_MAX_KEY_COOLDOWN_SECONDS = 90.0
_BASE_FAILURE_COOLDOWN_SECONDS = 1.5
_BASE_RETRY_DELAY_SECONDS = 1.0
_MAX_RETRY_DELAY_SECONDS = 30.0


def _load_gemini_api_keys():
    keys = []

    # Primary keys supported by Gemini SDK.
    for name in ["GEMINI_API_KEY", "GEMINI_PRO_API_KEY", "GOOGLE_API_KEY", "CHATGPT_API_KEY"]:
        value = os.getenv(name)
        if value:
            keys.append(value.strip())

    # Rotational key pattern: GOOGLE_API_KEY_1, GOOGLE_API_KEY_2, ...
    rotational_names = [name for name in os.environ.keys() if name.startswith("GOOGLE_API_KEY_")]

    def _rotation_sort_key(var_name):
        suffix = var_name.replace("GOOGLE_API_KEY_", "")
        return int(suffix) if suffix.isdigit() else 10**9

    for name in sorted(rotational_names, key=_rotation_sort_key):
        value = os.getenv(name)
        if value:
            keys.append(value.strip())

    # Optional comma-separated list support.
    extra = os.getenv("GEMINI_API_KEYS")
    if extra:
        for value in extra.split(","):
            value = value.strip()
            if value:
                keys.append(value)

    # Deduplicate while preserving order.
    seen = set()
    unique = []
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


class _GeminiKeyManager:
    def __init__(self, keys):
        self._keys = keys
        self._count = len(keys)
        self._next_idx = 0
        self._lock = threading.Lock()
        self._next_available_at = [0.0 for _ in range(self._count)]
        self._consecutive_failures = [0 for _ in range(self._count)]

    def _find_next_index(self, now):
        if self._count == 0:
            raise ValueError("Missing API keys. Set GEMINI_API_KEY/GOOGLE_API_KEY or GOOGLE_API_KEY_1..N.")

        wait_seconds = None
        selected_idx = None

        for offset in range(self._count):
            idx = (self._next_idx + offset) % self._count
            available_at = self._next_available_at[idx]
            if available_at <= now:
                selected_idx = idx
                break

            key_wait = max(0.0, available_at - now)
            if wait_seconds is None or key_wait < wait_seconds:
                wait_seconds = key_wait

        return selected_idx, wait_seconds

    def acquire(self):
        while True:
            with self._lock:
                now = time.time()
                idx, wait_seconds = self._find_next_index(now)
                if idx is not None:
                    # Reserve a short interval to reduce burst pressure per key.
                    self._next_available_at[idx] = now + _MIN_REQUEST_INTERVAL_SECONDS
                    self._next_idx = (idx + 1) % self._count
                    return idx, self._keys[idx]

            if wait_seconds is None:
                wait_seconds = _MIN_REQUEST_INTERVAL_SECONDS
            time.sleep(min(wait_seconds, 1.0))

    def mark_success(self, idx):
        with self._lock:
            self._consecutive_failures[idx] = 0

    def mark_failure(self, idx, retryable=True, permanent=False):
        with self._lock:
            if permanent:
                # Key is permanently invalid (e.g. API_KEY_INVALID). Quarantine for 24h.
                self._consecutive_failures[idx] = 999
                self._next_available_at[idx] = time.time() + 86400.0
                return
            if retryable:
                self._consecutive_failures[idx] += 1
            else:
                # Non-retryable errors still incur a tiny cooldown to avoid hot looping.
                self._consecutive_failures[idx] = max(1, self._consecutive_failures[idx])

            failure_count = self._consecutive_failures[idx]
            cooldown = min(
                _MAX_KEY_COOLDOWN_SECONDS,
                _BASE_FAILURE_COOLDOWN_SECONDS * (2 ** max(0, failure_count - 1)),
            )
            jitter = random.uniform(0.0, 0.35)
            self._next_available_at[idx] = max(self._next_available_at[idx], time.time() + cooldown + jitter)


_GEMINI_KEYS = _load_gemini_api_keys()

# Tier detection based on key count:
#   1 key  = paid tier  → high RPM limit, no extra throttling
#   >1 key = free tier  → low RPM per key (~15 RPM), need per-key throttling
_IS_PAID_TIER = len(_GEMINI_KEYS) == 1

if _IS_PAID_TIER:
    # Paid tier: 1000+ RPM, minimal interval just to avoid burst issues.
    _MIN_REQUEST_INTERVAL_SECONDS = 0.1
else:
    # Free tier: ~15 RPM per key. With round-robin, per-key interval of 2.0s
    # means each key sees 1 request every (N_keys * 2.0)s — well within limits.
    _MIN_REQUEST_INTERVAL_SECONDS = 2.0

_KEY_MANAGER = _GeminiKeyManager(_GEMINI_KEYS)


def get_tier_info():
    """Return tier detection info for logging by RAG scripts."""
    return {
        "is_paid": _IS_PAID_TIER,
        "num_keys": len(_GEMINI_KEYS),
        "tier": "paid" if _IS_PAID_TIER else "free",
        "interval": _MIN_REQUEST_INTERVAL_SECONDS,
    }


def _extract_status_code(error):
    # Best-effort extraction across SDK/client error types.
    for attr in ["status_code", "code", "http_status"]:
        value = getattr(error, attr, None)
        if isinstance(value, int):
            return value

    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code

    msg = str(error)
    match = re.search(r"\b(429|500|502|503|504)\b", msg)
    if match:
        return int(match.group(1))
    return None


def _is_retryable_error(error):
    status_code = _extract_status_code(error)
    if status_code in {429, 500, 502, 503, 504}:
        return True

    message = str(error).lower()
    transient_markers = [
        "timeout",
        "temporarily unavailable",
        "connection reset",
        "connection aborted",
        "service unavailable",
        "rate limit",
    ]
    return any(marker in message for marker in transient_markers)


def _is_invalid_key_error(error):
    """Returns True when the API key itself is dead/unauthorized (should skip permanently)."""
    msg = str(error).lower()
    return any(m in msg for m in [
        "api key not found",
        "api_key_invalid",
        "invalid api key",
        "invalid_api_key",
        "consumer_suspended",
        "has been suspended",
    ])


def _retry_delay_seconds(attempt_index):
    exp_delay = min(_MAX_RETRY_DELAY_SECONDS, _BASE_RETRY_DELAY_SECONDS * (2 ** attempt_index))
    return exp_delay + random.uniform(0.0, 0.35)


def _generate_content_with_rotation(model, contents, generation_config=None, max_retries=_MAX_API_RETRIES):
    last_error = None
    retry_count = 0
    max_key_skips = len(_GEMINI_KEYS) + 1  # cap invalid-key skips to avoid infinite loop

    for _total_attempt in range(max_retries + max_key_skips):
        key_idx, api_key = _KEY_MANAGER.acquire()

        try:
            client = _create_genai_client(api_key=api_key)
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=generation_config,
            )
            _KEY_MANAGER.mark_success(key_idx)
            return response

        except Exception as error:
            last_error = error

            if _is_invalid_key_error(error):
                _KEY_MANAGER.mark_failure(key_idx, permanent=True)
                logging.warning(f"API key index {key_idx} is permanently invalid, skipping to next key.")
                continue  # try next key immediately, no delay, no retry count

            retryable = _is_retryable_error(error)
            _KEY_MANAGER.mark_failure(key_idx, retryable=retryable)

            if retryable and retry_count < max_retries - 1:
                retry_count += 1
                delay = _retry_delay_seconds(retry_count - 1)
                logging.warning(f"Gemini request failed (retry {retry_count}/{max_retries - 1}), retrying in {delay:.2f}s: {error}")
                time.sleep(delay)
                continue

            raise

    if last_error:
        raise last_error
    raise RuntimeError("Gemini request failed without a captured exception")


async def _generate_content_with_rotation_async(model, contents, generation_config=None, max_retries=_MAX_API_RETRIES):
    last_error = None
    retry_count = 0
    max_key_skips = len(_GEMINI_KEYS) + 1

    for _total_attempt in range(max_retries + max_key_skips):
        key_idx, api_key = _KEY_MANAGER.acquire()

        try:
            client = _create_genai_client(api_key=api_key)
            response = await client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=generation_config,
            )
            _KEY_MANAGER.mark_success(key_idx)
            return response

        except Exception as error:
            last_error = error

            if _is_invalid_key_error(error):
                _KEY_MANAGER.mark_failure(key_idx, permanent=True)
                logging.warning(f"API key index {key_idx} is permanently invalid (async), skipping to next key.")
                continue

            retryable = _is_retryable_error(error)
            _KEY_MANAGER.mark_failure(key_idx, retryable=retryable)

            if retryable and retry_count < max_retries - 1:
                retry_count += 1
                delay = _retry_delay_seconds(retry_count - 1)
                logging.warning(f"Gemini async request failed (retry {retry_count}/{max_retries - 1}), retrying in {delay:.2f}s: {error}")
                await asyncio.sleep(delay)
                continue

            raise

    if last_error:
        raise last_error
    raise RuntimeError("Gemini async request failed without a captured exception")


def _build_generation_contents(prompt, chat_history=None):
    if not chat_history:
        return prompt

    transcript = []
    for message in chat_history:
        role = message.get("role", "user")
        content = message.get("content", "")
        transcript.append(f"{role}: {content}")
    transcript.append(f"user: {prompt}")
    return "\n\n".join(transcript)


def _create_genai_client(api_key=GEMINI_API_KEY):
    if not api_key:
        raise ValueError("Missing API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY).")
    return genai.Client(api_key=api_key)


def _map_finish_reason(response):
    try:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return "finished"

        finish_reason = getattr(candidates[0], "finish_reason", None)
        if finish_reason is None:
            return "finished"

        finish_reason_str = str(finish_reason).upper()
        if "MAX_TOKENS" in finish_reason_str:
            return "max_output_reached"
        return "finished"
    except Exception:
        return "finished"

def count_tokens(text, model=None):
    if not text:
        return 0
    if not model:
        model = "gemini-3-flash-preview"
    try:
        key_idx, api_key = _KEY_MANAGER.acquire()
        client = _create_genai_client(api_key=api_key)
        token_info = client.models.count_tokens(model=model, contents=text)
        _KEY_MANAGER.mark_success(key_idx)
        return int(getattr(token_info, "total_tokens", 0) or 0)
    except Exception as error:
        retryable = _is_retryable_error(error)
        try:
            _KEY_MANAGER.mark_failure(key_idx, retryable=retryable)
        except Exception:
            pass
        # Fallback estimate when token counting fails (e.g. transient API error).
        return max(1, len(text) // 4)

def ChatGPT_API_with_finish_reason(model, prompt, api_key=GEMINI_API_KEY, chat_history=None):
    if not model:
        model = "gemini-3-flash-preview"
    try:
        contents = _build_generation_contents(prompt, chat_history)
        response = _generate_content_with_rotation(
            model=model,
            contents=contents,
            generation_config=types.GenerateContentConfig(temperature=0),
            max_retries=_MAX_API_RETRIES,
        )
        finish_reason = _map_finish_reason(response)
        return response.text, finish_reason
    except Exception as e:
        logging.error(f"Gemini call failed: {e}")
        return "Error", "finished"



def ChatGPT_API(model, prompt, api_key=GEMINI_API_KEY, chat_history=None):
    if not model:
        model = "gemini-3-flash-preview"
    try:
        contents = _build_generation_contents(prompt, chat_history)
        response = _generate_content_with_rotation(
            model=model,
            contents=contents,
            generation_config=types.GenerateContentConfig(temperature=0),
            max_retries=_MAX_API_RETRIES,
        )
        return response.text
    except Exception as e:
        logging.error(f"Gemini call failed: {e}")
        return "Error"
            

async def ChatGPT_API_async(model, prompt, api_key=GEMINI_API_KEY):
    if not model:
        model = "gemini-3-flash-preview"
    try:
        response = await _generate_content_with_rotation_async(
            model=model,
            contents=prompt,
            generation_config=types.GenerateContentConfig(temperature=0),
            max_retries=_MAX_API_RETRIES,
        )
        return response.text
    except Exception as e:
        logging.error(f"Gemini async call failed: {e}")
        return "Error"
            
            
def get_json_content(response):
    start_idx = response.find("```json")
    if start_idx != -1:
        start_idx += 7
        response = response[start_idx:]
        
    end_idx = response.rfind("```")
    if end_idx != -1:
        response = response[:end_idx]
    
    json_content = response.strip()
    return json_content
         

def extract_json(content):
    if not content or content.strip() == "Error":
        return {}
    try:
        # First, try to extract JSON enclosed within ```json and ```
        start_idx = content.find("```json")
        if start_idx != -1:
            start_idx += 7  # Adjust index to start after the delimiter
            end_idx = content.rfind("```")
            json_content = content[start_idx:end_idx].strip()
        else:
            # If no delimiters, assume entire content could be JSON
            json_content = content.strip()

        # Clean up common issues that might cause parsing errors
        json_content = json_content.replace('None', 'null')  # Replace Python None with JSON null
        json_content = json_content.replace('\n', ' ').replace('\r', ' ')  # Remove newlines
        json_content = ' '.join(json_content.split())  # Normalize whitespace

        # Attempt to parse and return the JSON object
        return json.loads(json_content)
    except json.JSONDecodeError as e:
        logging.error(f"Failed to extract JSON: {e}")
        # Try to clean up the content further if initial parsing fails
        try:
            # Remove any trailing commas before closing brackets/braces
            json_content = json_content.replace(',]', ']').replace(',}', '}')
            return json.loads(json_content)
        except:
            logging.error("Failed to parse JSON even after cleanup")
            return {}
    except Exception as e:
        logging.error(f"Unexpected error while extracting JSON: {e}")
        return {}

def write_node_id(data, node_id=0):
    if isinstance(data, dict):
        data['node_id'] = str(node_id).zfill(4)
        node_id += 1
        for key in list(data.keys()):
            if 'nodes' in key:
                node_id = write_node_id(data[key], node_id)
    elif isinstance(data, list):
        for index in range(len(data)):
            node_id = write_node_id(data[index], node_id)
    return node_id

def get_nodes(structure):
    if isinstance(structure, dict):
        structure_node = copy.deepcopy(structure)
        structure_node.pop('nodes', None)
        nodes = [structure_node]
        for key in list(structure.keys()):
            if 'nodes' in key:
                nodes.extend(get_nodes(structure[key]))
        return nodes
    elif isinstance(structure, list):
        nodes = []
        for item in structure:
            nodes.extend(get_nodes(item))
        return nodes
    
def structure_to_list(structure):
    if isinstance(structure, dict):
        nodes = []
        nodes.append(structure)
        if 'nodes' in structure:
            nodes.extend(structure_to_list(structure['nodes']))
        return nodes
    elif isinstance(structure, list):
        nodes = []
        for item in structure:
            nodes.extend(structure_to_list(item))
        return nodes

    
def get_leaf_nodes(structure):
    if isinstance(structure, dict):
        if not structure['nodes']:
            structure_node = copy.deepcopy(structure)
            structure_node.pop('nodes', None)
            return [structure_node]
        else:
            leaf_nodes = []
            for key in list(structure.keys()):
                if 'nodes' in key:
                    leaf_nodes.extend(get_leaf_nodes(structure[key]))
            return leaf_nodes
    elif isinstance(structure, list):
        leaf_nodes = []
        for item in structure:
            leaf_nodes.extend(get_leaf_nodes(item))
        return leaf_nodes

def is_leaf_node(data, node_id):
    # Helper function to find the node by its node_id
    def find_node(data, node_id):
        if isinstance(data, dict):
            if data.get('node_id') == node_id:
                return data
            for key in data.keys():
                if 'nodes' in key:
                    result = find_node(data[key], node_id)
                    if result:
                        return result
        elif isinstance(data, list):
            for item in data:
                result = find_node(item, node_id)
                if result:
                    return result
        return None

    # Find the node with the given node_id
    node = find_node(data, node_id)

    # Check if the node is a leaf node
    if node and not node.get('nodes'):
        return True
    return False

def get_last_node(structure):
    return structure[-1]


def extract_text_from_pdf(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    ###return text not list 
    text=""
    for page_num in range(len(pdf_reader.pages)):
        page = pdf_reader.pages[page_num]
        text+=page.extract_text()
    return text

def get_pdf_title(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    meta = pdf_reader.metadata
    title = meta.title if meta and meta.title else 'Untitled'
    return title

def get_text_of_pages(pdf_path, start_page, end_page, tag=True):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    text = ""
    for page_num in range(start_page-1, end_page):
        page = pdf_reader.pages[page_num]
        page_text = page.extract_text()
        if tag:
            text += f"<start_index_{page_num+1}>\n{page_text}\n<end_index_{page_num+1}>\n"
        else:
            text += page_text
    return text

def get_first_start_page_from_text(text):
    start_page = -1
    start_page_match = re.search(r'<start_index_(\d+)>', text)
    if start_page_match:
        start_page = int(start_page_match.group(1))
    return start_page

def get_last_start_page_from_text(text):
    start_page = -1
    # Find all matches of start_index tags
    start_page_matches = re.finditer(r'<start_index_(\d+)>', text)
    # Convert iterator to list and get the last match if any exist
    matches_list = list(start_page_matches)
    if matches_list:
        start_page = int(matches_list[-1].group(1))
    return start_page


def sanitize_filename(filename, replacement='-'):
    # In Linux, only '/' and '\0' (null) are invalid in filenames.
    # Null can't be represented in strings, so we only handle '/'.
    return filename.replace('/', replacement)

def get_pdf_name(pdf_path):
    # Extract PDF name
    if isinstance(pdf_path, str):
        pdf_name = os.path.basename(pdf_path)
    elif isinstance(pdf_path, BytesIO):
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        meta = pdf_reader.metadata
        pdf_name = meta.title if meta and meta.title else 'Untitled'
        pdf_name = sanitize_filename(pdf_name)
    return pdf_name


class JsonLogger:
    def __init__(self, file_path):
        # Extract PDF name for logger name
        pdf_name = get_pdf_name(file_path)
            
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"{pdf_name}_{current_time}.json"
        os.makedirs("./logs", exist_ok=True)
        # Initialize empty list to store all messages
        self.log_data = []

    def log(self, level, message, **kwargs):
        if isinstance(message, dict):
            self.log_data.append(message)
        else:
            self.log_data.append({'message': message})
        # Add new message to the log data
        
        # Write entire log data to file
        with open(self._filepath(), "w") as f:
            json.dump(self.log_data, f, indent=2)

    def info(self, message, **kwargs):
        self.log("INFO", message, **kwargs)

    def error(self, message, **kwargs):
        self.log("ERROR", message, **kwargs)

    def debug(self, message, **kwargs):
        self.log("DEBUG", message, **kwargs)

    def exception(self, message, **kwargs):
        kwargs["exception"] = True
        self.log("ERROR", message, **kwargs)

    def _filepath(self):
        return os.path.join("logs", self.filename)
    



def list_to_tree(data):
    def get_parent_structure(structure):
        """Helper function to get the parent structure code"""
        if not structure:
            return None
        parts = str(structure).split('.')
        return '.'.join(parts[:-1]) if len(parts) > 1 else None
    
    # First pass: Create nodes and track parent-child relationships
    nodes = {}
    root_nodes = []
    
    for item in data:
        structure = item.get('structure')
        node = {
            'title': item.get('title'),
            'start_index': item.get('start_index'),
            'end_index': item.get('end_index'),
            'nodes': []
        }
        
        nodes[structure] = node
        
        # Find parent
        parent_structure = get_parent_structure(structure)
        
        if parent_structure:
            # Add as child to parent if parent exists
            if parent_structure in nodes:
                nodes[parent_structure]['nodes'].append(node)
            else:
                root_nodes.append(node)
        else:
            # No parent, this is a root node
            root_nodes.append(node)
    
    # Helper function to clean empty children arrays
    def clean_node(node):
        if not node['nodes']:
            del node['nodes']
        else:
            for child in node['nodes']:
                clean_node(child)
        return node
    
    # Clean and return the tree
    return [clean_node(node) for node in root_nodes]

def add_preface_if_needed(data):
    if not isinstance(data, list) or not data:
        return data

    if data[0]['physical_index'] is not None and data[0]['physical_index'] > 1:
        preface_node = {
            "structure": "0",
            "title": "Preface",
            "physical_index": 1,
        }
        data.insert(0, preface_node)
    return data



def get_page_tokens(pdf_path, model=None, pdf_parser="PyPDF2"):
    if pdf_parser == "PyPDF2":
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        page_list = []
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            page_text = page.extract_text()
            token_length = count_tokens(page_text, model=model)
            page_list.append((page_text, token_length))
        return page_list
    elif pdf_parser == "PyMuPDF":
        if isinstance(pdf_path, BytesIO):
            pdf_stream = pdf_path
            doc = pymupdf.open(stream=pdf_stream, filetype="pdf")
        elif isinstance(pdf_path, str) and os.path.isfile(pdf_path) and pdf_path.lower().endswith(".pdf"):
            doc = pymupdf.open(pdf_path)
        page_list = []
        for page in doc:
            page_text = page.get_text()
            token_length = count_tokens(page_text, model=model)
            page_list.append((page_text, token_length))
        return page_list
    else:
        raise ValueError(f"Unsupported PDF parser: {pdf_parser}")

        

def get_text_of_pdf_pages(pdf_pages, start_page, end_page):
    text = ""
    for page_num in range(start_page-1, end_page):
        text += pdf_pages[page_num][0]
    return text

def get_text_of_pdf_pages_with_labels(pdf_pages, start_page, end_page):
    text = ""
    for page_num in range(start_page-1, end_page):
        text += f"<physical_index_{page_num+1}>\n{pdf_pages[page_num][0]}\n<physical_index_{page_num+1}>\n"
    return text

def get_number_of_pages(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    num = len(pdf_reader.pages)
    return num



def post_processing(structure, end_physical_index):
    # First convert page_number to start_index in flat list
    for i, item in enumerate(structure):
        item['start_index'] = item.get('physical_index')
        if i < len(structure) - 1:
            if structure[i + 1].get('appear_start') == 'yes':
                item['end_index'] = structure[i + 1]['physical_index']-1
            else:
                item['end_index'] = structure[i + 1]['physical_index']
        else:
            item['end_index'] = end_physical_index
    tree = list_to_tree(structure)
    if len(tree)!=0:
        return tree
    else:
        ### remove appear_start 
        for node in structure:
            node.pop('appear_start', None)
            node.pop('physical_index', None)
        return structure

def clean_structure_post(data):
    if isinstance(data, dict):
        data.pop('page_number', None)
        data.pop('start_index', None)
        data.pop('end_index', None)
        if 'nodes' in data:
            clean_structure_post(data['nodes'])
    elif isinstance(data, list):
        for section in data:
            clean_structure_post(section)
    return data

def remove_fields(data, fields=['text']):
    if isinstance(data, dict):
        return {k: remove_fields(v, fields)
            for k, v in data.items() if k not in fields}
    elif isinstance(data, list):
        return [remove_fields(item, fields) for item in data]
    return data

def print_toc(tree, indent=0):
    for node in tree:
        print('  ' * indent + node['title'])
        if node.get('nodes'):
            print_toc(node['nodes'], indent + 1)

def print_json(data, max_len=40, indent=2):
    def simplify_data(obj):
        if isinstance(obj, dict):
            return {k: simplify_data(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [simplify_data(item) for item in obj]
        elif isinstance(obj, str) and len(obj) > max_len:
            return obj[:max_len] + '...'
        else:
            return obj
    
    simplified = simplify_data(data)
    print(json.dumps(simplified, indent=indent, ensure_ascii=False))


def remove_structure_text(data):
    if isinstance(data, dict):
        data.pop('text', None)
        if 'nodes' in data:
            remove_structure_text(data['nodes'])
    elif isinstance(data, list):
        for item in data:
            remove_structure_text(item)
    return data


def check_token_limit(structure, limit=110000, model=None):
    list = structure_to_list(structure)
    for node in list:
        num_tokens = count_tokens(node['text'], model=model)
        if num_tokens > limit:
            print(f"Node ID: {node['node_id']} has {num_tokens} tokens")
            print("Start Index:", node['start_index'])
            print("End Index:", node['end_index'])
            print("Title:", node['title'])
            print("\n")


def convert_physical_index_to_int(data):
    if isinstance(data, list):
        for i in range(len(data)):
            # Check if item is a dictionary and has 'physical_index' key
            if isinstance(data[i], dict) and 'physical_index' in data[i]:
                if isinstance(data[i]['physical_index'], str):
                    if data[i]['physical_index'].startswith('<physical_index_'):
                        data[i]['physical_index'] = int(data[i]['physical_index'].split('_')[-1].rstrip('>').strip())
                    elif data[i]['physical_index'].startswith('physical_index_'):
                        data[i]['physical_index'] = int(data[i]['physical_index'].split('_')[-1].strip())
    elif isinstance(data, str):
        if data.startswith('<physical_index_'):
            data = int(data.split('_')[-1].rstrip('>').strip())
        elif data.startswith('physical_index_'):
            data = int(data.split('_')[-1].strip())
        # Check data is int
        if isinstance(data, int):
            return data
        else:
            return None
    return data


def convert_page_to_int(data):
    for item in data:
        if 'page' in item and isinstance(item['page'], str):
            try:
                item['page'] = int(item['page'])
            except ValueError:
                # Keep original value if conversion fails
                pass
    return data


def add_node_text(node, pdf_pages):
    if isinstance(node, dict):
        start_page = node.get('start_index')
        end_page = node.get('end_index')
        node['text'] = get_text_of_pdf_pages(pdf_pages, start_page, end_page)
        if 'nodes' in node:
            add_node_text(node['nodes'], pdf_pages)
    elif isinstance(node, list):
        for index in range(len(node)):
            add_node_text(node[index], pdf_pages)
    return


def add_node_text_with_labels(node, pdf_pages):
    if isinstance(node, dict):
        start_page = node.get('start_index')
        end_page = node.get('end_index')
        node['text'] = get_text_of_pdf_pages_with_labels(pdf_pages, start_page, end_page)
        if 'nodes' in node:
            add_node_text_with_labels(node['nodes'], pdf_pages)
    elif isinstance(node, list):
        for index in range(len(node)):
            add_node_text_with_labels(node[index], pdf_pages)
    return


async def generate_node_summary(node, model=None):
    prompt = f"""You are given a part of a document, your task is to generate a description of the partial document about what are main points covered in the partial document.

    Partial Document Text: {node['text']}
    
    Directly return the description, do not include any other text.
    """
    response = await ChatGPT_API_async(model, prompt)
    return response


async def generate_summaries_for_structure(structure, model=None):
    nodes = structure_to_list(structure)
    tasks = [generate_node_summary(node, model=model) for node in nodes]
    summaries = await asyncio.gather(*tasks)
    
    for node, summary in zip(nodes, summaries):
        node['summary'] = summary
    return structure


def create_clean_structure_for_description(structure):
    """
    Create a clean structure for document description generation,
    excluding unnecessary fields like 'text'.
    """
    if isinstance(structure, dict):
        clean_node = {}
        # Only include essential fields for description
        for key in ['title', 'node_id', 'summary', 'prefix_summary']:
            if key in structure:
                clean_node[key] = structure[key]
        
        # Recursively process child nodes
        if 'nodes' in structure and structure['nodes']:
            clean_node['nodes'] = create_clean_structure_for_description(structure['nodes'])
        
        return clean_node
    elif isinstance(structure, list):
        return [create_clean_structure_for_description(item) for item in structure]
    else:
        return structure


def generate_doc_description(structure, model=None):
    prompt = f"""Your are an expert in generating descriptions for a document.
    You are given a structure of a document. Your task is to generate a one-sentence description for the document, which makes it easy to distinguish the document from other documents.
        
    Document Structure: {structure}
    
    Directly return the description, do not include any other text.
    """
    response = ChatGPT_API(model, prompt)
    return response


def reorder_dict(data, key_order):
    if not key_order:
        return data
    return {key: data[key] for key in key_order if key in data}


def format_structure(structure, order=None):
    if not order:
        return structure
    if isinstance(structure, dict):
        if 'nodes' in structure:
            structure['nodes'] = format_structure(structure['nodes'], order)
        if not structure.get('nodes'):
            structure.pop('nodes', None)
        structure = reorder_dict(structure, order)
    elif isinstance(structure, list):
        structure = [format_structure(item, order) for item in structure]
    return structure


class ConfigLoader:
    def __init__(self, default_path: str = None):
        if default_path is None:
            default_path = Path(__file__).parent / "config.yaml"
        self._default_dict = self._load_yaml(default_path)

    @staticmethod
    def _load_yaml(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _validate_keys(self, user_dict):
        unknown_keys = set(user_dict) - set(self._default_dict)
        if unknown_keys:
            raise ValueError(f"Unknown config keys: {unknown_keys}")

    def load(self, user_opt=None) -> config:
        """
        Load the configuration, merging user options with default values.
        """
        if user_opt is None:
            user_dict = {}
        elif isinstance(user_opt, config):
            user_dict = vars(user_opt)
        elif isinstance(user_opt, dict):
            user_dict = user_opt
        else:
            raise TypeError("user_opt must be dict, config(SimpleNamespace) or None")

        self._validate_keys(user_dict)
        merged = {**self._default_dict, **user_dict}
        return config(**merged)
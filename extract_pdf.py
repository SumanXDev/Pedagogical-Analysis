import sys, pdfplumber
sys.stdout.reconfigure(encoding='utf-8')
pdf = pdfplumber.open('qGEN Project Plan.pdf')
print(f'Total pages: {len(pdf.pages)}')
for i, p in enumerate(pdf.pages):
    txt = p.extract_text() or '(no text extracted)'
    # sanitize surrogates
    txt = txt.encode('utf-8', errors='replace').decode('utf-8')
    print(f'\n--- PAGE {i+1} ---')
    print(txt)

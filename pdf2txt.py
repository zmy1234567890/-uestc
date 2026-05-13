import sys
import os
from PyPDF2 import PdfReader

def pdf_to_txt(pdf_path, output_dir="knowledge"):
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    out_path = os.path.join(output_dir, f"{base}.txt")

    reader = PdfReader(pdf_path)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                f.write(f"=== 第 {i+1} 页 ===\n")
                f.write(text + "\n\n")

    print(f"已转换: {pdf_path} -> {out_path} ({len(reader.pages)} 页)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python pdf2txt.py <pdf文件路径> [pdf文件路径2 ...]")
        print("  或: python pdf2txt.py <pdf目录>")
    else:
        for arg in sys.argv[1:]:
            if os.path.isdir(arg):
                for fname in os.listdir(arg):
                    if fname.lower().endswith(".pdf"):
                        pdf_to_txt(os.path.join(arg, fname))
            elif os.path.isfile(arg) and arg.lower().endswith(".pdf"):
                pdf_to_txt(arg)

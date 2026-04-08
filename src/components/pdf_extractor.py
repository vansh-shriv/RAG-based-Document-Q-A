"""
PDF Extraction Module
Extracts text from PDF files using pdfplumber
"""
import pdfplumber
from typing import List, Tuple


def extract_text_from_pdf(pdf_path: str) -> Tuple[str, List[str]]:
    """
    Extract text from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Tuple of (full_text, page_texts)
    """
    full_text = ""
    page_texts = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    page_texts.append(text)
                    full_text += text + "\n"
        
        return full_text, page_texts
    
    except Exception as e:
        raise ValueError(f"Error extracting text from PDF: {str(e)}")


def clean_text(text: str) -> str:
    """
    Clean extracted text by removing extra whitespace and newlines.
    
    Args:
        text: Raw extracted text
        
    Returns:
        Cleaned text
    """
    # Remove multiple newlines
    text = "\n".join(line for line in text.split("\n") if line.strip())
    
    # Remove extra spaces
    text = " ".join(text.split())
    
    return text

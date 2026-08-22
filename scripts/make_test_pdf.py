"""Generates a tiny sample PDF so you can smoke-test the pipeline without
hunting for a real document. Run: python scripts/make_test_pdf.py"""
from fpdf import FPDF

TEXT = """
Haskell Basic Types

Haskell has several basic types. Bool represents logical values, either
True or False. Char represents a single character. Lists are written as
[T], for example [Bool] is a list of booleans and [Char] is a list of
characters. A String is simply a list of characters, so String and [Char]
are the same type. Tuples are fixed-size collections of possibly different
types, written like (Bool, Char). Type annotations use the :: operator,
for example x :: Int declares that x has type Int.
"""

pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_margins(15, 15, 15)
pdf.set_font("Helvetica", size=12)
pdf.write(8, TEXT.strip().replace("\n", " "))
pdf.output("sample.pdf")
print("Wrote sample.pdf")

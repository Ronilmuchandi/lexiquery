# Generates two SYNTHETIC test contracts (fair vs one-sided) in data/contracts/
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

FAIR = ("Fair Freelance Agreement", [
    ("Services", "The Contractor will provide web design services described in a written statement of work agreed by both parties."),
    ("Payment", "The Client will pay each invoice within thirty days of receipt. Late payments accrue a modest late fee as stated on the invoice."),
    ("Revisions", "The fee includes two rounds of revisions. Additional revisions are billed at the Contractor's standard hourly rate."),
    ("Term and Termination", "Either party may end this agreement with thirty days written notice. The Client pays for all work completed up to the termination date."),
    ("Intellectual Property", "Ownership of the finished work transfers to the Client once all invoices are paid in full. The Contractor keeps ownership of tools and methods created before this agreement."),
    ("Confidentiality", "Each party will keep the other's confidential information private during the agreement and for two years afterwards."),
    ("Limitation of Liability", "Each party's total liability under this agreement is limited to the fees paid or payable under it."),
    ("Independent Contractor", "The Contractor is an independent contractor and is free to work for other clients."),
    ("Governing Law", "This agreement is governed by the laws of the State of Missouri. The parties will first try to resolve disputes through good faith discussion."),
    ("Entire Agreement", "This is the entire agreement between the parties. Changes must be made in writing and signed by both parties."),
])

HARSH = ("One-Sided Freelance Agreement", [
    ("Services", "The Contractor will perform any services the Company requests at any time, whether or not they are described in writing."),
    ("Payment", "The Company will pay the Contractor only when the Company, in its sole discretion, decides the work is satisfactory. The Company may withhold payment indefinitely."),
    ("Revisions", "The Contractor must make unlimited revisions at no additional charge until the Company is satisfied."),
    ("Term and Renewal", "This agreement renews automatically for successive periods of five years. The Contractor may cancel only by giving one hundred eighty days written notice by registered mail."),
    ("Termination", "The Company may terminate this agreement at any time, for any reason, without notice and without payment for work already done. The Contractor may not terminate early."),
    ("Intellectual Property", "The Company owns everything the Contractor creates during or before this agreement, including prior and unrelated work, forever and throughout the universe."),
    ("Non-Compete", "For five years after this agreement ends, the Contractor may not work for any other client anywhere in the world in any related or unrelated field."),
    ("Liability", "The Contractor is fully liable for all losses of any kind, including indirect and consequential losses, without any limit. The Company has no liability to the Contractor under any circumstances."),
    ("Penalties", "If the Contractor misses any deadline, the Contractor must pay the Company ten thousand dollars for each day of delay."),
    ("Changes", "The Company may change any term of this agreement at any time by email. The Contractor may not change any term."),
])

styles = getSampleStyleSheet()
for filename, (title, clauses) in [("test_fair_freelance.pdf", FAIR), ("test_harsh_freelance.pdf", HARSH)]:
    doc = SimpleDocTemplate("data/contracts/" + filename, pagesize=letter)
    story = [Paragraph("SYNTHETIC TEST CONTRACT - NOT A REAL AGREEMENT", styles["Heading3"]),
             Paragraph(title, styles["Title"]),
             Paragraph("This agreement is between the Company and the Contractor.", styles["Normal"]),
             Spacer(1, 12)]
    for i, (name, text) in enumerate(clauses, 1):
        story.append(Paragraph(f"{i}. {name}. {text}", styles["Normal"]))
        story.append(Spacer(1, 8))
    doc.build(story)
    print("created", filename)

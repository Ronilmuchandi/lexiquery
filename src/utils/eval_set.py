# Evaluation questions. Each question lists the heading of the clause that answers it.
# Questions are plain user wording, not copied from the clause text.

EVAL_SET = [
    # NDA_Basic
    {"contract": "NDA_Basic", "question": "What counts as confidential information?", "heading": "Definition of Confidential Information"},
    {"contract": "NDA_Basic", "question": "Which information is not covered by the confidentiality duty?", "heading": "Exclusions from Confidential Information"},
    {"contract": "NDA_Basic", "question": "What must I do to protect the information I receive?", "heading": "Obligations of Receiving Party"},
    {"contract": "NDA_Basic", "question": "How long does my duty to keep things secret last?", "heading": "Time Periods"},
    {"contract": "NDA_Basic", "question": "Does signing this make us business partners?", "heading": "Relationships"},
    {"contract": "NDA_Basic", "question": "What if a court decides one part of the agreement is invalid?", "heading": "Severability"},
    {"contract": "NDA_Basic", "question": "Can we change this agreement just by agreeing verbally?", "heading": "Integration"},
    {"contract": "NDA_Basic", "question": "If the other side does not enforce a right once, do they lose it?", "heading": "Waiver"},
    {"contract": "NDA_Basic", "question": "Can I report suspected illegal activity to the government without being liable?", "heading": "Notice of Immunity"},
    # test_fair_freelance
    {"contract": "test_fair_freelance", "question": "What work will the contractor actually do?", "heading": "Services"},
    {"contract": "test_fair_freelance", "question": "How many days does the client have to pay an invoice?", "heading": "Payment"},
    {"contract": "test_fair_freelance", "question": "How many rounds of changes are included in the price?", "heading": "Revisions"},
    {"contract": "test_fair_freelance", "question": "How can either side end the agreement?", "heading": "Term and Termination"},
    {"contract": "test_fair_freelance", "question": "Who owns the finished work and when?", "heading": "Intellectual Property"},
    {"contract": "test_fair_freelance", "question": "How long must both sides keep each other's information private?", "heading": "Confidentiality"},
    {"contract": "test_fair_freelance", "question": "Is there a cap on how much either side can owe the other?", "heading": "Limitation of Liability"},
    {"contract": "test_fair_freelance", "question": "Can the contractor take on other clients?", "heading": "Independent Contractor"},
    {"contract": "test_fair_freelance", "question": "Which state's law applies?", "heading": "Governing Law"},
    {"contract": "test_fair_freelance", "question": "Can the agreement be changed informally?", "heading": "Entire Agreement"},
    # test_harsh_freelance
    {"contract": "test_harsh_freelance", "question": "What work can the company demand from me?", "heading": "Services"},
    {"contract": "test_harsh_freelance", "question": "When do I get paid?", "heading": "Payment"},
    {"contract": "test_harsh_freelance", "question": "How many revisions do I have to do?", "heading": "Revisions"},
    {"contract": "test_harsh_freelance", "question": "Does the contract renew automatically and how do I cancel?", "heading": "Term and Renewal"},
    {"contract": "test_harsh_freelance", "question": "Can the company end the contract whenever it wants?", "heading": "Termination"},
    {"contract": "test_harsh_freelance", "question": "Who owns the work I create?", "heading": "Intellectual Property"},
    {"contract": "test_harsh_freelance", "question": "Can I work for other clients after the contract ends?", "heading": "Non-Compete"},
    {"contract": "test_harsh_freelance", "question": "How much am I responsible for if something goes wrong?", "heading": "Liability"},
    {"contract": "test_harsh_freelance", "question": "What happens if I miss a deadline?", "heading": "Penalties"},
    {"contract": "test_harsh_freelance", "question": "Can the company change the terms later?", "heading": "Changes"},
    # real_lease1 (real public template; PDF not committed, see README)
    {"contract": "real_lease1", "question": "How much is the monthly rent and when is it due?", "heading": "RENT"},
    {"contract": "real_lease1", "question": "Is a late fee charged if rent is paid late?", "heading": "LATE FEE"},
    {"contract": "real_lease1", "question": "Can I keep a pet in the apartment?", "heading": "PETS"},
    {"contract": "real_lease1", "question": "Am I allowed to sublet the apartment?", "heading": "SUBLETTING"},
    {"contract": "real_lease1", "question": "Is smoking allowed inside?", "heading": "SMOKING POLICY"},
    {"contract": "real_lease1", "question": "What happens if I fail to pay rent on time?", "heading": "DEFAULT"},
]

# Questions these contracts do NOT answer (for later "not covered" tests)
UNANSWERABLE = [
    {"contract": "NDA_Basic", "question": "Which state's law governs this agreement?"},
    {"contract": "test_fair_freelance", "question": "Is there an arbitration clause?"},
    {"contract": "test_harsh_freelance", "question": "Does the contract include health insurance for the contractor?"},
]

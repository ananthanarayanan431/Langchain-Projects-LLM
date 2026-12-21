"""Hand-written questions and the file that truly answers each one.

Several questions share vocabulary with the wrong document (warranty, shipping,
30 days, battery...), which is exactly where plain vector search gets confused.
"""

EVAL_SET = [
    ("How long is the warranty on an e-bike battery?", "warranty-battery.md"),
    ("Is crash damage to my frame covered?", "warranty-frame.md"),
    ("Who pays for shipping when I send back a helmet?", "shipping.md"),
    ("Can I get my money back on a bike I rode 30 km?", "returns.md"),
    ("How should I store the battery over the winter break?", "battery-care.md"),
    ("My inseam is 83 cm, which frame should I order?", "sizing.md"),
    ("When should I replace my brake pads?", "maintenance.md"),
    ("What pressure should I run in 40 mm gravel tyres?", "tyre-pressure.md"),
    ("Is there interest-free financing?", "financing.md"),
    ("Is the bike fit fee refundable?", "stores.md"),
    ("What voids the battery warranty?", "warranty-battery.md"),
    ("How fast is express delivery?", "shipping.md"),
]

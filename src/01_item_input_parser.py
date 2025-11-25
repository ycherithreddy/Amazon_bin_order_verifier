# src/01_item_input_parser.py

import re

class ItemInputParser:
    """
    Normalizes ordered items given by the user.

    Acceptable formats:
    -------------------
    A) List of dicts:
        [
            {"name": "Beats BT OV EXEC SLV", "quantity": 1},
            {"name": "Nerf Zipfire", "quantity": 2}
        ]

    B) Raw string (comma or newline separated):
        "Beats BT OV EXEC SLV:1
         Nerf Zipfire:2"

    C) Streamlit JSON-like input
    
    Output:
    -------
    A dictionary:
        {
            "beats bt ov exec slv": 1,
            "nerf zipfire": 2
        }
    """

    @staticmethod
    def normalize_name(name: str) -> str:
        """Lowercase, remove special characters, trim spaces."""
        if not isinstance(name, str):
            return ""
        name = name.strip().lower()
        name = re.sub(r"[^a-z0-9\s]+", "", name)  # remove symbols
        name = re.sub(r"\s+", " ", name)  # collapse spaces
        return name

    @staticmethod
    def parse_quantity(q):
        """Convert quantity to a positive int."""
        try:
            q = int(q)
            return max(1, q)
        except:
            return 1  # default fallback

    def parse(self, user_input):
        """
        Accepts various input formats and returns a dict:
        { normalized_item_name: quantity }
        """

        parsed = {}

        # --------------------------------------------------------
        # Case A: Already in list-of-dicts format
        # --------------------------------------------------------
        if isinstance(user_input, list):
            for item in user_input:
                name = self.normalize_name(item.get("name", ""))
                qty = self.parse_quantity(item.get("quantity", 1))
                if name:
                    parsed[name] = qty
            return parsed

        # --------------------------------------------------------
        # Case B: Raw string
        # --------------------------------------------------------
        if isinstance(user_input, str):
            # Split by newlines or commas
            lines = re.split(r"[\n,]+", user_input)

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Accept formats "item:qty" or "item qty"
                if ":" in line:
                    name_part, qty_part = line.split(":", 1)
                elif " " in line:
                    match = re.match(r"(.*)\s+(\d+)$", line)
                    if match:
                        name_part = match.group(1)
                        qty_part = match.group(2)
                    else:
                        name_part, qty_part = line, 1
                else:
                    name_part, qty_part = line, 1

                name = self.normalize_name(name_part)
                qty = self.parse_quantity(qty_part)

                if name:
                    parsed[name] = qty

            return parsed

        # --------------------------------------------------------
        # Case C: Anything else (error)
        # --------------------------------------------------------
        raise ValueError(
            "Invalid input format. Provide a list of dicts or string."
        )


# ------------------------------------------------------------
# Convenience function
# ------------------------------------------------------------
def parse_order_input(user_input):
    """Helper function for external modules."""
    parser = ItemInputParser()
    return parser.parse(user_input)

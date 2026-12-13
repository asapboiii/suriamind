"""Fault classes and the plain-language advice shown to the homeowner."""

FAULT_CLASSES = ["clean", "dust", "bird_droppings", "physical_damage", "shading"]

RECOMMENDATIONS = {
    "clean": "Panel is clean and operating normally. No action needed.",
    "dust": "Dust detected. Clean the panel surface with water and a soft cloth within 3 days.",
    "bird_droppings": "Bird droppings detected. Clean the affected area within 2 days to prevent hot spots.",
    "physical_damage": "Physical damage detected. Contact a certified technician for inspection.",
    "shading": "Shading detected. Check for nearby objects or vegetation blocking the panel.",
    "unknown": "Could not classify the image. Please retake the photo in daylight.",
}

SEVERITY = {
    "clean": "normal", "dust": "warning", "bird_droppings": "warning",
    "physical_damage": "critical", "shading": "warning", "unknown": "warning",
}


def describe(fault: str) -> tuple[str, str]:
    """(severity, recommendation) for a fault name."""
    return SEVERITY.get(fault, "warning"), RECOMMENDATIONS.get(fault, RECOMMENDATIONS["unknown"])

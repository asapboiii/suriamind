import json

from langchain_core.tools import tool

from suriamind.vision.predict import predict


@tool
def analyse_panel_image(image_path: str, panel_id: str) -> str:
    """Diagnose a solar panel photo (dust, bird droppings, physical damage, shading).
    Returns the fault type, confidence, severity and a maintenance recommendation."""
    try:
        result = predict(image_path)
        result["panel_id"] = panel_id
        return json.dumps(result)
    except Exception as exc:
        return json.dumps({"fault_type": "unknown", "error": str(exc)})

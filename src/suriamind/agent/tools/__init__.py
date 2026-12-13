"""All tools the agent may call. Add a new capability = add a file + list it here."""
from suriamind.agent.tools.alert_tool import send_alert
from suriamind.agent.tools.anomaly_tool import check_anomaly
from suriamind.agent.tools.forecast_tool import forecast_solar
from suriamind.agent.tools.optimize_tool import optimize_energy
from suriamind.agent.tools.vision_tool import analyse_panel_image
from suriamind.agent.tools.weather_tool import get_live_weather

ALL_TOOLS = [get_live_weather, forecast_solar, check_anomaly,
             analyse_panel_image, optimize_energy, send_alert]

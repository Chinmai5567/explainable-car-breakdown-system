"""Diagnostic AI Chatbot powered by local automotive KB and user diagnosis history."""

from __future__ import annotations

from typing import Any

KNOWLEDGE_BASE = [
    {
        "keywords": ["overheat", "overheating", "temperature", "hot", "steam", "radiator", "coolant"],
        "title": "Engine Overheating",
        "answer": (
            "Engine overheating usually occurs when heat cannot leave the cooling system effectively. "
            "Common causes include a stuck-closed thermostat, low coolant from a leaking hose or radiator, "
            "a failed radiator cooling fan, or a worn water pump.\n\n"
            "**What to do safely:** Pull over as soon as it is safe, turn off the engine, and let it cool "
            "for at least 30-45 minutes. Never open a hot radiator cap. Arrange a cooling system inspection "
            "before driving further."
        ),
    },
    {
        "keywords": ["battery", "alternator", "dim", "headlight", "charge", "charging", "electrical"],
        "title": "Battery & Charging System Failure",
        "answer": (
            "Battery failure is commonly caused by an aged 12V battery (typically 3-5 years old), "
            "corroded or loose battery terminals, a failing alternator that isn't recharging the battery, "
            "or parasitic drain from lights/accessories left on.\n\n"
            "**Recommended check:** Look for dim headlights, slow engine cranking, or the red battery "
            "warning light, and have a technician test both battery voltage and alternator output."
        ),
    },
    {
        "keywords": ["won't start", "wont start", "not starting", "difficulty starting", "crank", "start"],
        "title": "Car Won't Start / Difficulty Starting",
        "answer": (
            "When a car won't start, the issue typically falls into three areas:\n"
            "1. **Battery/Starter:** Clicking sound or no cranking suggests a weak battery or starter motor.\n"
            "2. **Ignition:** Cranks normally but sputters can point to worn spark plugs or ignition coils.\n"
            "3. **Fuel:** Cranks strongly without firing may indicate a fuel pump or fuel filter issue.\n\n"
            "If you see a battery warning light or dim headlights alongside hard starting, run our Symptom Checker "
            "to see how SHAP weighs those indicators."
        ),
    },
    {
        "keywords": ["fuel", "mileage", "consumption", "mpg", "petrol", "diesel", "gas"],
        "title": "Increasing Fuel Consumption",
        "answer": (
            "Rising fuel consumption can stem from clogged fuel injectors, a dirty engine air filter, "
            "a failing oxygen (O2) or Mass Airflow (MAF) sensor, worn spark plugs, or even under-inflated tires.\n\n"
            "A routine air filter check, tire pressure check, and fuel/ignition diagnostic scan can help "
            "pinpoint the cause."
        ),
    },
    {
        "keywords": ["check engine", "cel", "engine light", "warning light"],
        "title": "Check Engine Light",
        "answer": (
            "The Check Engine Light indicates that the vehicle's onboard computer detected an emission, "
            "ignition, fuel, or sensor irregularity. A **steady** light means you should schedule a diagnostic "
            "scan soon (sometimes as simple as a loose fuel cap or O2 sensor). A **flashing** light indicates "
            "a severe misfire that can damage the catalytic converter—reduce speed and arrange prompt inspection."
        ),
    },
    {
        "keywords": ["brake", "brakes", "break", "breaks", "stopping", "spongy", "squeal", "grind", "screech", "screeching"],
        "title": "Brake System Safety",
        "answer": (
            "Brake symptoms such as a spongy pedal, grinding noise, or longer stopping distance are "
            "**safety-critical**. Common causes include worn brake pads, scored rotors, low brake fluid, "
            "or air/leaks in hydraulic lines. Avoid driving at speed and arrange an immediate professional "
            "brake inspection."
        ),
    },
    {
        "keywords": ["steering", "vibration", "pulling", "shake", "suspension"],
        "title": "Steering & Suspension",
        "answer": (
            "Heavy steering, pulling to one side, or vibration can be caused by low power steering fluid, "
            "unbalanced wheels, misalignment, or worn tie-rods/ball joints. If steering feels stiff or "
            "unstable, drive cautiously at low speed and schedule an immediate inspection."
        ),
    },
    {
        "keywords": ["transmission", "gear", "slipping", "shift", "clutch"],
        "title": "Transmission & Gear Slipping",
        "answer": (
            "Gear slipping, delayed engagement, or hard shifting often points to low/degraded transmission "
            "fluid, worn clutch components, or a faulty shift solenoid. Avoid heavy acceleration or towing "
            "and have a transmission specialist inspect the fluid and controls."
        ),
    },
    {
        "keywords": ["smoke", "exhaust", "tailpipe", "catalytic"],
        "title": "Exhaust Smoke",
        "answer": (
            "Exhaust smoke color offers a clue: **black smoke** suggests an overly rich fuel mixture, "
            "**blue smoke** indicates oil burning, and **thick white smoke** (after warm-up) can mean "
            "coolant is entering the combustion chamber. Keep the cabin ventilated and arrange an inspection."
        ),
    },
    {
        "keywords": ["shap", "explain", "explainable", "how does", "ai work", "model"],
        "title": "How Explainable AI (SHAP) Works Here",
        "answer": (
            "Our system uses a trained Random Forest Classifier paired with **SHAP (SHapley Additive exPlanations)**. "
            "For every prediction, SHAP calculates how much each symptom and vehicle attribute pushed the "
            "predicted fault probability up (positive contribution) or down (negative contribution), so you can "
            "see *why* the model reached its conclusion."
        ),
    },
]


def generate_chatbot_response(
    user_message: str,
    recent_diagnoses: list[dict[str, Any]] | None = None,
    vehicles: list[dict[str, Any]] | None = None,
    use_ollama: bool = False,
    ollama_base_url: str = "http://localhost:11434",
    ollama_model: str = "llama3.2",
) -> dict[str, str]:
    """Generate a grounded diagnostic assistant reply using Ollama (if active) or local KB + history."""
    msg = (user_message or "").strip()
    if not msg:
        return {
            "reply": "Please enter a question about car symptoms, maintenance, or your diagnosis history.",
            "source": "Assistant Prompt",
        }

    if use_ollama:
        from utils.ollama_ai import generate_ollama_chat_reply

        ollama_res = generate_ollama_chat_reply(
            user_message=msg,
            recent_diagnoses=recent_diagnoses,
            vehicles=vehicles,
            base_url=ollama_base_url,
            model=ollama_model,
        )
        if ollama_res.get("ok"):
            return {
                "reply": ollama_res["reply"],
                "source": ollama_res["source"],
            }

    lower = msg.lower()

    # Check if user is asking about their own history / last diagnosis
    if any(
        phrase in lower
        for phrase in ["my last", "my recent", "my diagnosis", "my history", "predicted for me"]
    ):
        if recent_diagnoses:
            latest = recent_diagnoses[0]
            reply = (
                f"Your most recent recorded diagnosis (on {latest['created_at']}) was "
                f"**{latest['predicted_fault']}** with **{latest['confidence_score']}%** confidence "
                f"and **{latest['severity_level']}** severity.\n\n"
                f"**Why it was predicted:** {latest['explanation_summary']}\n\n"
                "Reminder: This is a software-based educational prediction and does not replace a "
                "certified mechanical inspection."
            )
            return {"reply": reply, "source": "Your Diagnosis History"}
        return {
            "reply": (
                "You don't have any saved diagnoses yet. Head over to the **Symptom Checker** "
                "to run your first AI diagnosis!"
            ),
            "source": "Your Diagnosis History",
        }

    # Match best KB entry by keyword hits
    best_entry = None
    best_hits = 0
    for entry in KNOWLEDGE_BASE:
        hits = sum(1 for kw in entry["keywords"] if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_entry = entry

    if best_entry and best_hits > 0:
        return {
            "reply": (
                f"{best_entry['answer']}\n\n"
                "*Note: Educational diagnostic guidance only — always consult a qualified mechanic for repairs.*"
            ),
            "source": best_entry["title"],
        }

    return {
        "reply": (
            "I can help explain car symptoms and diagnostic concepts! Try asking:\n"
            "- *Why is my car overheating?*\n"
            "- *What causes battery failure?*\n"
            "- *What should I do if my car won't start?*\n"
            "- *Why is my fuel consumption increasing?*\n"
            "- *What does a check engine light mean?*\n"
            "- *What was my last diagnosis?*"
        ),
        "source": "Diagnostic Knowledge Base",
    }

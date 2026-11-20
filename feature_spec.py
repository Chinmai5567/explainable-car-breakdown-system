"""Shared feature, symptom, and fault category specifications for ML & UI."""

SYMPTOMS = [
    {
        "key": "engine_overheating",
        "label": "Engine Overheating",
        "description": "Temperature gauge rising into red zone or steam from hood",
        "icon": "bi-thermometer-high",
        "safety_critical": True,
    },
    {
        "key": "difficulty_starting",
        "label": "Difficulty Starting",
        "description": "Slow cranking, clicking sound, or repeated attempts needed to start",
        "icon": "bi-key",
        "safety_critical": False,
    },
    {
        "key": "battery_warning_light",
        "label": "Battery Warning Light",
        "description": "Red battery icon illuminated on the instrument cluster",
        "icon": "bi-battery-half",
        "safety_critical": False,
    },
    {
        "key": "check_engine_light",
        "label": "Check Engine Light",
        "description": "Amber/yellow engine warning indicator on dashboard",
        "icon": "bi-exclamation-triangle",
        "safety_critical": False,
    },
    {
        "key": "unusual_engine_noise",
        "label": "Unusual Engine Noise",
        "description": "Knocking, squealing, grinding, or ticking from engine bay",
        "icon": "bi-volume-up",
        "safety_critical": False,
    },
    {
        "key": "excessive_fuel_consumption",
        "label": "Excessive Fuel Consumption",
        "description": "Noticeable drop in mileage or frequent refueling required",
        "icon": "bi-fuel-pump",
        "safety_critical": False,
    },
    {
        "key": "smoke_from_exhaust",
        "label": "Smoke from Exhaust",
        "description": "Thick white, blue, or black smoke coming from the tailpipe",
        "icon": "bi-cloud-haze2",
        "safety_critical": True,
    },
    {
        "key": "brake_problems",
        "label": "Brake Problems",
        "description": "Spongy pedal, grinding noise, squealing, or longer stopping distance",
        "icon": "bi-octagon-half",
        "safety_critical": True,
    },
    {
        "key": "poor_acceleration",
        "label": "Poor Acceleration",
        "description": "Sluggish throttle response or hesitation when pressing accelerator",
        "icon": "bi-speedometer",
        "safety_critical": False,
    },
    {
        "key": "steering_difficulty",
        "label": "Steering Difficulty",
        "description": "Heavy steering wheel, pulling to one side, or stiff turns",
        "icon": "bi-compass",
        "safety_critical": True,
    },
    {
        "key": "vehicle_vibration",
        "label": "Vehicle Vibration",
        "description": "Shaking in steering wheel, floorboard, or seats while driving",
        "icon": "bi-activity",
        "safety_critical": False,
    },
    {
        "key": "fluid_leakage",
        "label": "Fluid Leakage",
        "description": "Visible puddles or drips under the parked vehicle",
        "icon": "bi-droplet-half",
        "safety_critical": False,
    },
    {
        "key": "dim_headlights",
        "label": "Dim Headlights",
        "description": "Headlights or interior lights flickering or unusually dim",
        "icon": "bi-lightbulb",
        "safety_critical": False,
    },
    {
        "key": "rough_idling",
        "label": "Rough Idling",
        "description": "Engine sputters, shakes, or stalls when stopped at idle",
        "icon": "bi-lightning-charge",
        "safety_critical": False,
    },
    {
        "key": "gear_slipping",
        "label": "Gear Slipping",
        "description": "Delayed gear engagement, sudden RPM flare, or hard shifting",
        "icon": "bi-gear-wide-connected",
        "safety_critical": False,
    },
]

SYMPTOM_KEYS = [s["key"] for s in SYMPTOMS]
SYMPTOM_LABEL_MAP = {s["key"]: s["label"] for s in SYMPTOMS}

FAULT_CATEGORIES = [
    "Battery and Electrical System Failure",
    "Engine Overheating",
    "Cooling System Problems",
    "Fuel System Problems",
    "Ignition System Problems",
    "Brake System Problems",
    "Transmission Problems",
    "Engine Performance Problems",
    "Exhaust System Problems",
    "Steering and Suspension Problems",
]

FUEL_TYPES = ["Petrol", "Diesel", "CNG", "Electric"]
TRANSMISSION_TYPES = ["Manual", "Automatic", "CVT", "DCT"]

VEHICLE_CATALOG = {
    "Car": {
        "Maruti Suzuki": ["Swift", "Baleno", "WagonR", "Dzire", "Brezza", "Ertiga"],
        "Hyundai": ["i20", "Creta", "Venue", "Grand i10 Nios", "Verna"],
        "Tata": ["Nexon", "Punch", "Altroz", "Tiago", "Harrier"],
        "Honda": ["City", "Amaze", "Elevate"],
        "Toyota": ["Innova Crysta", "Fortuner", "Glanza", "Urban Cruiser Hyryder"],
        "Mahindra": ["XUV700", "Scorpio-N", "Thar", "Bolero"],
        "Kia": ["Seltos", "Sonet", "Carens"],
    },
    "Two-Wheeler": {
        "Hero": ["Splendor+", "HF Deluxe", "Passion Pro", "Xpulse 200"],
        "Honda": ["Activa 6G", "Shine", "Unicorn", "Hornet 2.0"],
        "Bajaj": ["Pulsar 150", "Pulsar NS200", "Platina", "Dominar 400"],
        "TVS": ["Apache RTR 160", "Jupiter", "NTORQ 125", "Raider 125"],
        "Royal Enfield": ["Classic 350", "Hunter 350", "Bullet 350", "Himalayan 450"],
        "Yamaha": ["FZ-S", "R15 V4", "MT-15", "Fascino 125"],
    },
}

FAULT_TO_ZONE = {
    "Battery and Electrical System Failure": "battery_electrical",
    "Engine Overheating": "engine_cooling",
    "Cooling System Problems": "engine_cooling",
    "Fuel System Problems": "fuel_system",
    "Ignition System Problems": "engine_cooling",
    "Brake System Problems": "brakes",
    "Transmission Problems": "transmission",
    "Engine Performance Problems": "engine_cooling",
    "Exhaust System Problems": "exhaust",
    "Steering and Suspension Problems": "steering_suspension",
}

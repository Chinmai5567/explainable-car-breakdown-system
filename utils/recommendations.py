"""Fault-specific intelligent diagnostic recommendations and preventive tips."""

from typing import Any

RECOMMENDATIONS_KB: dict[str, dict[str, Any]] = {
    "Battery and Electrical System Failure": {
        "possible_causes": [
            "Aged or sulfated 12V battery unable to hold charge",
            "Failing alternator or worn serpentine drive belt",
            "Loose, corroded, or oxidized battery terminal clamps",
            "Parasitic electrical drain from interior lights or accessories",
        ],
        "troubleshooting_steps": [
            "Visually inspect battery terminals for white/greenish corrosion or loose clamps (with ignition off).",
            "Check if interior dome lights or headlights were accidentally left on.",
            "Observe whether headlights brighten slightly when the engine revs (if running).",
        ],
        "next_steps": "Have a technician perform a battery load test and alternator charging output check.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Test battery health every 12 months, especially before extreme summer or winter weather.",
            "Keep battery terminals clean and tightly secured.",
            "Avoid running audio or AC accessories for long periods with the engine off.",
        ],
    },
    "Engine Overheating": {
        "possible_causes": [
            "Stuck-closed thermostat blocking coolant circulation",
            "Failed radiator cooling fan or fan relay",
            "Critically low coolant level from a leak or evaporation",
            "Blocked radiator fins or failing water pump",
        ],
        "troubleshooting_steps": [
            "Pull over safely and shut off the engine immediately if the temperature gauge enters the red zone.",
            "Wait at least 30-45 minutes for the engine to cool completely before inspecting under the hood.",
            "Visually check the translucent coolant overflow tank level without opening the pressurized radiator cap.",
        ],
        "next_steps": "Do not continue driving; arrange towing or immediate roadside/workshop cooling system inspection.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Check coolant reservoir levels monthly when the engine is cold.",
            "Flush and replace coolant according to the manufacturer's service interval.",
            "Inspect radiator hoses for swelling, cracks, or soft spots during routine servicing.",
        ],
    },
    "Cooling System Problems": {
        "possible_causes": [
            "Cracked or brittle radiator/heater hose",
            "Leaking water pump seal or radiator seam",
            "Faulty radiator pressure cap failing to maintain system pressure",
            "Air pockets trapped in the cooling circuit",
        ],
        "troubleshooting_steps": [
            "Check the ground beneath the front of the parked vehicle for bright green, pink, or orange coolant drips.",
            "Inspect the coolant expansion tank markings while the engine is cold.",
            "Note any sweet smell around the engine bay after driving.",
        ],
        "next_steps": "Schedule a cooling system pressure test at a service center before a minor leak causes overheating.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Use only the coolant specification recommended in your owner's manual.",
            "Replace aging rubber hoses proactively every 4-5 years.",
        ],
    },
    "Fuel System Problems": {
        "possible_causes": [
            "Partially clogged fuel injectors reducing spray atomization",
            "Restricted fuel filter starving the engine under load",
            "Weak in-tank fuel pump or failing fuel pressure regulator",
            "Contaminated or poor-quality fuel",
        ],
        "troubleshooting_steps": [
            "Note whether hesitation occurs mainly during acceleration or uphill driving.",
            "Ensure the fuel filler cap is tightened until it clicks (a loose cap can trigger warning lights).",
            "Refuel only at reputable stations and track fuel economy over the next two fills.",
        ],
        "next_steps": "Book a fuel pressure test and injector/filter inspection with a qualified mechanic.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Replace the fuel filter at recommended maintenance intervals.",
            "Avoid routinely driving with the fuel tank near empty, as fuel cools the in-tank pump.",
        ],
    },
    "Ignition System Problems": {
        "possible_causes": [
            "Worn or fouled spark plugs causing cylinder misfires",
            "Failing ignition coil pack or damaged spark plug wires",
            "Faulty crankshaft or camshaft position sensor",
        ],
        "troubleshooting_steps": [
            "Note whether the engine shakes more noticeably while idling at traffic lights.",
            "Check your maintenance log to see when spark plugs were last replaced.",
            "Avoid hard acceleration if the Check Engine Light is flashing (flashing indicates active misfire).",
        ],
        "next_steps": "Arrange a diagnostic scan and spark plug/ignition coil inspection soon.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Replace spark plugs according to your vehicle's mileage schedule.",
            "Address rough idling early to prevent unburned fuel from damaging the catalytic converter.",
        ],
    },
    "Brake System Problems": {
        "possible_causes": [
            "Worn brake pads or scored/warped brake rotors",
            "Low brake fluid or air/moisture inside hydraulic brake lines",
            "Sticking brake caliper or leaking wheel cylinder",
        ],
        "troubleshooting_steps": [
            "Do NOT attempt DIY disassembly of brake hydraulics.",
            "Test brake pedal feel gently at very low speed in a safe, empty area only if already stationary.",
            "Look through wheel spokes (if visible) or check around tires for dark fluid leaks.",
        ],
        "next_steps": "Stop driving if braking feels spongy or weak, and arrange immediate professional brake service.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Have brake pad thickness and rotor condition inspected every 10,000 km.",
            "Flush brake fluid every 2 years to prevent moisture buildup and corrosion.",
        ],
    },
    "Transmission Problems": {
        "possible_causes": [
            "Low or degraded automatic/CVT transmission fluid",
            "Worn clutch plate (manual) or internal clutch packs (automatic)",
            "Faulty shift solenoid or transmission control sensor",
        ],
        "troubleshooting_steps": [
            "Note whether gear slipping happens between specific gears or when the transmission is hot.",
            "Check the parking spot for reddish-brown fluid leaks under the center of the car.",
            "Avoid aggressive acceleration or towing until inspected.",
        ],
        "next_steps": "Schedule a specialist transmission fluid and diagnostic inspection promptly.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Service transmission fluid and filter at manufacturer-recommended intervals.",
            "Come to a complete stop before shifting between Reverse and Drive.",
        ],
    },
    "Engine Performance Problems": {
        "possible_causes": [
            "Severely clogged engine air filter restricting airflow",
            "Dirty Mass Airflow (MAF) sensor or carbon-fouled throttle body",
            "Vacuum leak or timing/compression issue",
        ],
        "troubleshooting_steps": [
            "Check your service records to see when the engine air filter was last changed.",
            "Note whether the Check Engine Light is steady or flashing.",
            "Avoid high-RPM driving until the cause of sluggish performance is verified.",
        ],
        "next_steps": "Visit a service center for an engine intake, sensor, and OBD diagnostic check.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Replace the engine air filter every 15,000-20,000 km (sooner in dusty conditions).",
            "Follow regular engine oil and filter change intervals.",
        ],
    },
    "Exhaust System Problems": {
        "possible_causes": [
            "Restricted or failing catalytic converter",
            "Faulty oxygen (O2) sensor causing rich fuel mixture",
            "Exhaust manifold gasket or muffler leak",
            "Oil or coolant entering the combustion chamber (blue or thick white smoke)",
        ],
        "troubleshooting_steps": [
            "Observe the smoke color carefully: black (rich fuel), blue (burning oil), thick white (coolant).",
            "Keep vehicle windows slightly open if exhaust odor is noticeable and avoid idling in enclosed spaces.",
            "Monitor engine oil and coolant levels over short intervals.",
        ],
        "next_steps": "Arrange an exhaust and emission system inspection promptly.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Fix misfires and oil leaks promptly to protect the catalytic converter.",
            "Use recommended fuel and engine oil grades.",
        ],
    },
    "Steering and Suspension Problems": {
        "possible_causes": [
            "Low power steering fluid or failing power steering pump/rack",
            "Worn tie-rod ends, ball joints, or control arm bushings",
            "Wheel misalignment, unbalanced tires, or worn shock absorbers/struts",
        ],
        "troubleshooting_steps": [
            "Visually check tire inflation pressures on all four wheels when tires are cold.",
            "Look for uneven tire tread wear on the inner or outer edges.",
            "Avoid high-speed driving or sharp maneuvers if steering feels heavy or unstable.",
        ],
        "next_steps": "Arrange an immediate steering, suspension, and wheel alignment inspection.",
        "professional_inspection_required": True,
        "preventive_tips": [
            "Check tire pressure monthly and rotate tires every 10,000 km.",
            "Get wheel alignment checked after hitting deep potholes or curbs.",
        ],
    },
}


def get_recommendations(predicted_fault: str) -> dict[str, Any]:
    """Return structured recommendations for the predicted fault category."""
    return RECOMMENDATIONS_KB.get(
        predicted_fault,
        {
            "possible_causes": ["Multiple mechanical or electrical factors may be involved."],
            "troubleshooting_steps": ["Record exact symptoms and when they occur."],
            "next_steps": "Schedule a professional vehicle inspection.",
            "professional_inspection_required": True,
            "preventive_tips": ["Follow your manufacturer's routine maintenance schedule."],
        },
    )

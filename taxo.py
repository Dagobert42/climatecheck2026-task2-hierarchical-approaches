TAXONOMY = {
    "0_0": "No disinformation narrative",
    "1_0": "Global warming is not happening",
    "1_1": "Ice/permafrost/snow cover isn't melting",
    "1_2": "We're heading into an ice age/global cooling",
    "1_3": "Weather is cold/snowing",
    "1_4": "Climate hasn't warmed/changed over the last (few) decade(s)",
    "1_5": "Oceans are cooling/not warming",
    "1_6": "Sea level rise is exaggerated/not accelerating",
    "1_7": "Extreme weather isn't increasing/has happened before/isn't linked to climate change",
    "1_8": "They changed the name from 'global warming' to 'climate change'",
    "2_0": "Human greenhouse gases are not causing climate change",
    "2_1": "It's natural cycles/variation",
    "2_2": "It's non-greenhouse gas human climate forcings (aerosols, land use)",
    "2_3": "There's no evidence for greenhouse effect/carbon dioxide driving climate change",
    "2_4": "CO2 is not rising/ocean pH is not falling",
    "2_5": "Human CO2 emissions are miniscule/not raising atmospheric CO2",
    "3_0": "Climate impacts/global warming is beneficial/not bad",
    "3_1": "Climate sensitivity is low/negative feedbacks reduce warming",
    "3_2": "Species/plants/reefs aren't showing climate impacts yet/are benefiting from climate change",
    "3_3": "CO2 is beneficial/not a pollutant",
    "3_4": "It's only a few degrees (or less)",
    "3_5": "Climate change does not contribute to human conflict/threaten national security",
    "3_6": "Climate change doesn't negatively impact health",
    "4_0": "Climate solutions won't work",
    "4_1": "Climate policies (mitigation or adaptation) are harmful",
    "4_2": "Climate policies are ineffective/flawed",
    "4_3": "It's too hard to solve",
    "4_4": "Clean energy technology/biofuels won't work",
    "4_5": "People need energy (e_g_, from fossil fuels/nuclear)",
    "5_0": "Climate movement/science is unreliable",
    "5_1": "Climate-related science is uncertain/unsound/unreliable (data, methods & models)",
    "5_2": "Climate movement is alarmist/wrong/political/biased/hypocritical (people or groups)",
    "5_3": "Climate change (science or policy) is a conspiracy (deception)"
}

taxonomy_level_1 = {
    k: v
    for k, v in TAXONOMY.items()
    if k.endswith("_0")
}

taxonomy_level_2 = {}
for k, v in TAXONOMY.items():
    prefix = k.split("_")[0]
    if prefix != "0":
        taxonomy_level_2.setdefault(prefix, {})[k] = v

taxonomy_str = "\n".join([f"{k}: {v}" for k, v in TAXONOMY.items()])

CLASS_REWARDS = {
    '0_0': 0.04241,
    '1_0': 0.70711,
    '1_1': 0.25,
    '1_2': 0.35355,
    '1_3': 0.44721,
    '1_4': 0.30151,
    '1_5': 1.0,
    '1_6': 0.27735,
    '1_7': 0.31623,
    '1_8': 1.0,
    '2_0': 0.70711,
    '2_1': 0.16222,
    '2_2': 1.0,
    '2_3': 0.1857,
    '2_4': 0.70711,
    '2_5': 0.40825,
    '3_0': 0.57735,
    '3_1': 0.5,
    '3_2': 0.28868,
    '3_3': 0.35355,
    '3_4': 0.37796,
    '3_5': 1.0,
    '3_6': 1.0,
    '4_1': 0.57735,
    '4_2': 0.44721,
    '4_3': 0.5,
    '4_4': 0.35355,
    '4_5': 0.57735,
    '5_1': 0.15076,
    '5_2': 0.70711,
    '5_3': 0.70711
}
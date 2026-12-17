import json
from pathlib import Path
import pandas as pd

TARGET_WARDS = ["F/S", "L", "K/W", "F/N"]
CSV_PATH = Path("data/complaints.csv")
OUTPUT_PATH = Path("data/seed_tickets.json")


def build_curated_tickets() -> list[dict]:
    """60 curated multilingual tickets (15 per non-BMC-CSV department) with built-in cross-lingual duplicates."""
    templates = [
        # --- WATER SUPPLY (15) ---
        ("Water Supply", "Supply Disruption", "mr", "F/S", "Parel", "आमच्या परिसरात तीन दिवसांपासून पिण्याचे पाणी येत नाही."),
        ("Water Supply", "Supply Disruption", "hi", "F/S", "Parel", "हमारे इलाके में पिछले तीन दिनों से पानी नहीं आ रहा है।"),
        ("Water Supply", "Supply Disruption", "en", "F/S", "Parel", "There has been no drinking water supply in Parel locality for 3 days."),
        ("Water Supply", "Supply Disruption", "hi-en", "L", "Kurla West", "Kurla West mein 2 din se nal mein paani nahi aa raha hai, bahut pareshani hai."),
        ("Water Supply", "Supply Disruption", "ta", "L", "Kurla West", "குர்லா மேற்கில் கடந்த இரண்டு நாட்களாக குடிநீர் வரவில்லை."),
        ("Water Supply", "Contaminated Water", "en", "K/W", "Andheri West", "Muddy and foul-smelling drinking water is coming from taps since morning."),
        ("Water Supply", "Contaminated Water", "mr", "K/W", "Andheri West", "अंधेरी पश्चिम येथे सकाळपासून नळातून गढूळ आणि दुर्गंधीयुक्त पाणी येत आहे."),
        ("Water Supply", "Contaminated Water", "hi-en", "K/W", "Andheri West", "Tap se ganda aur badboodar peene ka paani aa raha hai, log bimar ho rahe hain."),
        ("Water Supply", "Contaminated Water", "hi", "F/N", "Sion", "सायन में पीने के पानी से बहुत बदबू आ रही है और रंग पीला है।"),
        ("Water Supply", "Contaminated Water", "en", "F/N", "Sion", "Contaminated yellow water supplied in Sion residential taps today."),
        ("Water Supply", "Pipe Leakage", "en", "F/S", "Hindmata", "Main drinking water pipeline burst near Hindmata junction, clean water wasting."),
        ("Water Supply", "Pipe Leakage", "mr", "F/S", "Hindmata", "हिंदमाता जंक्शनजवळ पिण्याच्या पाण्याची मुख्य पाईपलाईन फुटली आहे."),
        ("Water Supply", "Pipe Leakage", "hi-en", "L", "Sakinaka", "Sakinaka main road pe paani ki pipeline phat gayi hai, hazaron liter paani beh raha hai."),
        ("Water Supply", "Pipe Leakage", "hi", "K/W", "Versova", "वर्सोवा में पानी की पाइपलाइन में बड़ा लीकेज है, तुरंत मरम्मत करें।"),
        ("Water Supply", "Pipe Leakage", "ta", "F/N", "Matunga", "மாதுங்கா பகுதியில் குடிநீர் குழாய் உடைந்து தண்ணீர் வீணாகிறது."),

        # --- SOLID WASTE (15) ---
        ("Solid Waste", "Uncollected Garbage", "mr", "K/W", "Andheri West", "आमच्या गल्लीत चार दिवसांपासून कचरा गाडी आली नाही, कचऱ्याचे ढीग साचले आहेत."),
        ("Solid Waste", "Uncollected Garbage", "hi", "K/W", "Andheri West", "अंधेरी वेस्ट में चार दिन से कचरा गाड़ी नहीं आई है, हर तरफ गंदगी है।"),
        ("Solid Waste", "Uncollected Garbage", "en", "K/W", "Andheri West", "Garbage collection van has not come to our lane in Andheri West for 4 days."),
        ("Solid Waste", "Uncollected Garbage", "hi-en", "L", "Kurla East", "Kurla East mein 3 din se kachra nahi uthaya gaya hai, bahut badboo hai."),
        ("Solid Waste", "Uncollected Garbage", "ta", "F/N", "Matunga", "மாதுங்காவில் மூன்று நாட்களாக குப்பை வண்டி வரவில்லை."),
        ("Solid Waste", "Overflowing Bin", "en", "F/S", "Lalbaug", "Public dustbin near Lalbaug market is completely overflowing with rotting waste."),
        ("Solid Waste", "Overflowing Bin", "mr", "F/S", "Lalbaug", "लालबाग मार्केटजवळील सार्वजनिक कचराकुंडी पूर्णपणे भरून वाहू लागली आहे."),
        ("Solid Waste", "Overflowing Bin", "hi-en", "F/S", "Lalbaug", "Lalbaug market ka dustbin overflow ho raha hai, kachra road pe faila hai."),
        ("Solid Waste", "Overflowing Bin", "hi", "L", "Chandivali", "चांदीवली में सार्वजनिक कूड़ेदान भर चुका है और बदबू फैल रही है।"),
        ("Solid Waste", "Overflowing Bin", "en", "F/N", "Wadala", "Overflowing municipal garbage bin outside Wadala station gate."),
        ("Solid Waste", "Illegal Dumping", "en", "L", "Kurla West", "Trucks are illegally dumping construction debris on the open plot near station."),
        ("Solid Waste", "Illegal Dumping", "hi-en", "L", "Kurla West", "Station ke paas khali plot pe roz raat ko construction malba dump ho raha hai."),
        ("Solid Waste", "Illegal Dumping", "mr", "K/W", "Juhu", "जुहू येथील मोकळ्या जागेवर बेकायदेशीरपणे राडारोडा टाकला जात आहे."),
        ("Solid Waste", "Illegal Dumping", "hi", "F/N", "Antop Hill", "एंटॉप हिल में सड़क किनारे अवैध रूप से कचरा और मलबा फेंका जा रहा है।"),
        ("Solid Waste", "Illegal Dumping", "en", "F/S", "Sewri", "Illegal dumping of industrial plastic waste along Sewri cross road."),

        # --- STREETLIGHTS & ELECTRICITY (15) ---
        ("Streetlights & Electricity", "Non-functional Streetlight", "mr", "F/N", "Sion", "सायन मुख्य रस्त्यावरील स्ट्रीट लाईट पाच दिवसांपासून बंद आहेत, रात्री अंधार असतो."),
        ("Streetlights & Electricity", "Non-functional Streetlight", "hi", "F/N", "Sion", "सायन मेन रोड की स्ट्रीट लाइट 5 दिन से बंद है, रात में पूरा अंधेरा रहता है।"),
        ("Streetlights & Electricity", "Non-functional Streetlight", "en", "F/N", "Sion", "Streetlights on Sion main road have not been working for 5 days, very unsafe."),
        ("Streetlights & Electricity", "Non-functional Streetlight", "hi-en", "K/W", "Andheri West", "Hamari gali ki street light ek hafte se band hai, raat mein chalna mushkil hai."),
        ("Streetlights & Electricity", "Non-functional Streetlight", "ta", "F/S", "Parel", "பரெல் தெருவில் உள்ள தெருவிளக்குகள் ஒரு வாரமாக எரியவில்லை."),
        ("Streetlights & Electricity", "Exposed Wire", "en", "L", "Sakinaka", "Live electric wire dangling low from the street pole near Sakinaka signal."),
        ("Streetlights & Electricity", "Exposed Wire", "hi-en", "L", "Sakinaka", "Sakinaka signal ke paas electric pole se open wire latak raha hai, sparking ho rahi hai."),
        ("Streetlights & Electricity", "Exposed Wire", "mr", "L", "Sakinaka", "साकीनाका सिग्नलजवळ विजेच्या खांबावरून उघडी तार लोंबकळत आहे, धोका आहे."),
        ("Streetlights & Electricity", "Exposed Wire", "hi", "F/S", "Currey Road", "करी रोड पर खंभे से नंगा बिजली का तार लटक रहा है, करंट का खतरा है।"),
        ("Streetlights & Electricity", "Exposed Wire", "en", "K/W", "Vile Parle West", "Exposed live cable hanging near bus stop in Vile Parle West."),
        ("Streetlights & Electricity", "Power Outage", "en", "K/W", "Versova", "Frequent power cuts every evening in Versova due to feeder pillar tripping."),
        ("Streetlights & Electricity", "Power Outage", "hi-en", "K/W", "Versova", "Versova mein roz shaam ko light jaati hai, feeder box kharab hai."),
        ("Streetlights & Electricity", "Power Outage", "mr", "F/N", "Wadala", "वडाळा परिसरात वारंवार वीज पुरवठा खंडित होत आहे."),
        ("Streetlights & Electricity", "Power Outage", "hi", "L", "Kurla West", "कुर्ला वेस्ट में पिछले दो दिनों से बार-बार बिजली कट रही है।"),
        ("Streetlights & Electricity", "Power Outage", "en", "F/S", "Parel", "Streetlight feeder box tripping repeatedly in Parel East."),

        # --- PUBLIC HEALTH & SAFETY (15) ---
        ("Public Health & Safety", "Stray Animal Menace", "en", "K/W", "Andheri West", "Aggressive stray dogs chasing school children near the main gate."),
        ("Public Health & Safety", "Stray Animal Menace", "hi-en", "K/W", "Andheri West", "School gate ke paas stray dogs bahut badh gaye hain, bachchon ke peeche bhaagte hain."),
        ("Public Health & Safety", "Stray Animal Menace", "mr", "K/W", "Andheri West", "शाळेच्या गेटजवळ भटक्या कुत्र्यांचा उपद्रव खूप वाढला आहे."),
        ("Public Health & Safety", "Stray Animal Menace", "hi", "L", "Kurla East", "कुर्ला ईस्ट में आवारा कुत्तों ने दो लोगों को काट लिया है, तुरंत कार्रवाई करें।"),
        ("Public Health & Safety", "Stray Animal Menace", "ta", "F/N", "Matunga", "மாதுங்கா பகுதியில் தெருநாய்கள் தொல்லை அதிகமாக உள்ளது."),
        ("Public Health & Safety", "Stagnant Water / Mosquitoes", "en", "F/S", "Hindmata", "Heavy mosquito breeding due to stagnant water, dengue risk, please send fogging team."),
        ("Public Health & Safety", "Stagnant Water / Mosquitoes", "hi", "F/S", "Hindmata", "हिंदमाता में जमा पानी से मच्छर बहुत बढ़ गए हैं, डेंगू का खतरा है, फॉगिंग करवाएं।"),
        ("Public Health & Safety", "Stagnant Water / Mosquitoes", "mr", "F/S", "Hindmata", "हिंदमाता परिसरात साचलेल्या पाण्यामुळे डास वाढले आहेत, धूर फवारणी करा."),
        ("Public Health & Safety", "Stagnant Water / Mosquitoes", "hi-en", "L", "Sakinaka", "Sakinaka mein machhar bahut badh gaye hain, malaria dengue ka dar hai."),
        ("Public Health & Safety", "Stagnant Water / Mosquitoes", "en", "F/N", "Sion", "Requesting urgent mosquito fogging near Sion hospital quarters."),
        ("Public Health & Safety", "Fallen Tree", "en", "F/N", "Matunga", "Large rain tree branch has fallen on the road blocking traffic near Five Gardens."),
        ("Public Health & Safety", "Fallen Tree", "mr", "F/N", "Matunga", "माटुंगा फाईव्ह गार्डन्सजवळ मोठे झाड रस्त्यावर कोसळले असून वाहतूक बंद आहे."),
        ("Public Health & Safety", "Fallen Tree", "hi-en", "F/N", "Matunga", "Five Gardens ke paas bada ped gir gaya hai, poora rasta block hai."),
        ("Public Health & Safety", "Fallen Tree", "hi", "K/W", "Juhu", "जुहू तारा रोड पर बड़ा पेड़ गिर गया है, गाड़ियां फंस गई हैं।"),
        ("Public Health & Safety", "Fallen Tree", "en", "F/S", "Parel", "Fallen tree blocking footpath and parked cars near Parel TT circle."),
    ]

    curated = []
    for idx, (cat, subcat, lang, ward, loc, text) in enumerate(templates, start=1):
        curated.append({
            "ticket_id": f"NG-SEED-{idx:04d}",
            "raw_text": text,
            "language": lang,
            "ward": ward,
            "locality": loc,
            "category_reported": subcat,
            "expected_category": cat,
            "upvotes": (idx * 3) % 18,
            "status": "Open",
            "created_at": f"2025-07-{(idx % 12) + 1:02d} 10:{(idx * 7) % 60:02d}:00",
            "source": "curated_seed",
        })
    return curated


def main():
    df = pd.read_csv(CSV_PATH)
    df = df[df["ward_code"].isin(TARGET_WARDS)].dropna(subset=["description", "ward_code"]).copy()

    # Stratified sample of 400 rows across languages (en, hi-en, mr, hi)
    lang_targets = {"en": 150, "hi-en": 110, "mr": 80, "hi": 60}
    sampled_parts = []
    for lang, n in lang_targets.items():
        subset = df[df["language"] == lang]
        take = min(n, len(subset))
        sampled_parts.append(subset.sample(n=take, random_state=42))

    bmc_sample = pd.concat(sampled_parts, ignore_index=True)

    bmc_records = []
    for _, row in bmc_sample.iterrows():
        bmc_records.append({
            "ticket_id": str(row["complaint_id"]),
            "raw_text": str(row["description"]).strip(),
            "language": str(row["language"]),
            "ward": str(row["ward_code"]),
            "locality": str(row["locality_text"]) if pd.notna(row["locality_text"]) else "",
            "category_reported": str(row["category_reported"]),
            "expected_category": None,  # To be classified semantically by Param 2
            "upvotes": int(row["upvotes"]) if pd.notna(row["upvotes"]) else 0,
            "status": str(row["status"]),
            "created_at": str(row["received_at"]),
            "source": "bmc_csv",
        })

    curated_records = build_curated_tickets()
    combined = bmc_records + curated_records

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(combined)} tickets to {OUTPUT_PATH}")
    print(f"  - BMC CSV rows: {len(bmc_records)} (Duplicates in slice: {sum(r['status'] == 'Closed - Duplicate' for r in bmc_records)})")
    print(f"  - Curated seed rows: {len(curated_records)}")
    print("  - Language breakdown:", pd.Series([r["language"] for r in combined]).value_counts().to_dict())
    print("  - Ward breakdown:", pd.Series([r["ward"] for r in combined]).value_counts().to_dict())


if __name__ == "__main__":
    main()
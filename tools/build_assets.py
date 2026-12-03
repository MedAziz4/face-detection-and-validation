"""Crée les cartes de test synthétiques, un GIF storyboard et le PDF de slides."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "test_images"
FONT = ImageFont.load_default()
CASES = [
    ("01_compliant", "CAS 1 · CONFORME", "identité connue · masque · coiffe", "compliant", "#087F6E"),
    ("02_no_mask", "CAS 2 · SANS MASQUE", "identité connue · masque absent", "non_compliant", "#C2413A"),
    ("03_no_cap", "CAS 3 · SANS COIFFE", "identité connue · coiffe absente", "non_compliant", "#C2413A"),
    ("04_unknown", "CAS 4 · INCONNU", "identité non enrôlée", "alert", "#C77D12"),
    ("05_no_face", "CAS 5 · SANS VISAGE", "aucun visage détecté", "no_face", "#596579"),
]

def font(size):
    for p in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        try: return ImageFont.truetype(p, size)
        except OSError: pass
    return FONT

def make_fixtures():
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (stem, title, sub, verdict, color) in enumerate(CASES):
        im = Image.new("RGB", (960, 540), "#F2F5F7")
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 960, 18), fill="#18324A")
        d.text((54, 58), "FIXTURE SYNTHÉTIQUE · MOCK", font=font(18), fill="#5B6B78")
        d.text((54, 106), title, font=font(36), fill="#18324A")
        d.text((54, 165), sub, font=font(23), fill="#435462")
        if "05_no_face" not in stem:
            d.ellipse((385, 225, 575, 415), fill="#E7C7A8", outline="#18324A", width=4)
            d.arc((425, 292, 470, 330), 5, 175, fill="#18324A", width=4)
            d.arc((490, 292, 535, 330), 5, 175, fill="#18324A", width=4)
            d.arc((450, 340, 510, 380), 10, 170, fill="#18324A", width=4)
            d.rectangle((335, 190, 625, 435), outline="#1C8291", width=3)
            d.text((340, 443), "Boîte visage illustrative, pas une détection", font=font(16), fill="#1C8291")
        d.rounded_rectangle((54, 470, 906, 515), radius=14, fill=color)
        d.text((78, 482), f"VERDICT DE DÉMO : {verdict.upper()}", font=font(21), fill="white")
        im.save(OUT / f"{stem}.png")

def make_gif():
    frames = []
    for stem, title, sub, verdict, color in CASES:
        im = Image.open(OUT / f"{stem}.png").convert("RGB").resize((800, 450))
        frames.extend([im.copy()] * 4)
    target = ROOT / "samples" / "backup_demo_storyboard.gif"
    frames[0].save(target, save_all=True, append_images=frames[1:], duration=700, loop=0)

def make_pdf():
    path = ROOT / "docs" / "presentation_personne3.pdf"
    w, h = landscape(A4)
    c = canvas.Canvas(str(path), pagesize=(w, h))
    navy, teal, pale = colors.HexColor("#18324A"), colors.HexColor("#1C8291"), colors.HexColor("#F2F5F7")
    slides = [
        ("Contrôle d’accès hospitalier", "Personne 3 · service coiffe et démonstration",
         ["But : vérifier masque et coiffe après détection et identification.", "Livrable de cette version : API, entraînement, comparaison A/B et mocks.", "Aucun jeu de données réel n’était présent dans le dossier."]),
        ("Une gateway relie quatre services", "Les contrats HTTP restent petits et remplaçables.",
         ["Détecteur → boîte visage en pixels x,y,w,h.", "Gateway → face_crop pour masque, head_crop pour coiffe.", "Verdicts : compliant, non_compliant, alert, manual_check, no_face.", "Le détecteur de cette démo est un mock, clairement signalé."]),
        ("Le cadrage A/B est prêt à mesurer", "A utilise face_crop. B utilise head_crop, étendu vers le haut.",
         ["Même manifest, mêmes sujets dans les mêmes partitions.", "Mesures prévues : accuracy, recall cap, precision, F1 et matrices.", "Résultats : À MESURER, faute d’images annotées.", "Aucun gagnant n’est choisi sans résultat observé."]),
        ("Le service coiffe suit le contrat", "MobileNetV2 gelé, GAP, dropout 0,3 et sortie sigmoid.",
         ["MobileNetV2 preprocess_input à l’entraînement et à l’inférence.", "cap=0, no_cap=1 ; score > 0,5 signifie no_cap.", "Le modèle se charge au démarrage. /health expose le mode.", "Le mode mock ne constitue pas une prédiction de vision."]),
        ("La démo couvre cinq situations", "Les fixtures présentes sont des cartes synthétiques.",
         ["Conforme, sans masque, sans coiffe, identité inconnue, sans visage.", "Les mocks retournent les verdicts attendus par scénario.", "À remplacer par cinq images consenties avant la soutenance."]),
        ("Risques et prochaines étapes", "Les métriques dépendent des données réelles et du détecteur.",
         ["Collecter et annoter des images variées avec consentement.", "Vérifier visuellement 20 crops tête sur personnes coiffées.", "Entraîner A et B, puis publier les deux matrices sans inventer de score.", "Brancher le crops.py partagé et le détecteur réel ou son stand-in déclaré."]),
    ]
    for idx, (title, subtitle, bullets) in enumerate(slides, 1):
        c.setFillColor(pale); c.rect(0, 0, w, h, fill=1, stroke=0)
        c.setFillColor(navy); c.rect(0, h-22, w, 22, fill=1, stroke=0)
        c.setFillColor(navy); c.setFont("Helvetica-Bold", 27 if idx == 1 else 24)
        c.drawString(48, h-78, title)
        c.setFillColor(teal); c.setFont("Helvetica", 15); c.drawString(48, h-108, subtitle)
        y = h-165
        c.setFillColor(navy); c.setFont("Helvetica", 17)
        for line in bullets:
            c.setFillColor(teal); c.circle(59, y+5, 4, fill=1, stroke=0)
            c.setFillColor(navy); c.drawString(76, y, line)
            y -= 41
        if idx == 1:
            # Illustration vectorielle originale de la zone contrôlée.
            c.setStrokeColor(teal); c.setLineWidth(4)
            c.roundRect(w-210, 105, 145, 340, 18, fill=0, stroke=1)
            c.setFillColor(colors.HexColor("#DCECEF")); c.roundRect(w-192, 123, 109, 300, 12, fill=1, stroke=0)
            c.setFillColor(navy); c.circle(w-138, 318, 38, fill=1, stroke=0)
            c.setFillColor(colors.HexColor("#E7C7A8")); c.circle(w-138, 309, 28, fill=1, stroke=0)
            c.setFillColor(teal); c.wedge(w-169, 313, w-107, 348, 0, 180, fill=1, stroke=0)
            c.setFillColor(navy); c.roundRect(w-178, 170, 80, 95, 24, fill=1, stroke=0)
            c.setStrokeColor(colors.HexColor("#91BFC4")); c.setLineWidth(2)
            c.line(w-192, 286, w-83, 286); c.line(w-192, 275, w-83, 275)
            c.setFillColor(teal); c.setFont("Helvetica-Bold", 9); c.drawCentredString(w-138, 137, "ZONE DE SOINS")
            c.setFillColor(colors.HexColor("#647482")); c.setFont("Helvetica", 8)
            c.drawCentredString(w-138, 88, "Illustration schématique")
        c.setFillColor(colors.HexColor("#647482")); c.setFont("Helvetica", 9)
        c.drawString(48, 24, "Source : plan hospital_access_control_plan_v2.pdf, sections 3–10. Les résultats sont à mesurer.")
        c.drawRightString(w-48, 24, f"{idx} / {len(slides)}")
        c.showPage()
    c.save()

if __name__ == "__main__":
    make_fixtures()
    make_gif()
    make_pdf()
    print("Created synthetic fixtures, backup storyboard GIF, and slide PDF.")

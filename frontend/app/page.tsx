"use client";

import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

type Language = "fr" | "en" | "ar";
type Theme = "light" | "dark";
type FaceDetection = { box: number[]; score: number };
type FaceResult = FaceDetection & {
  maskLabel?: "mask" | "no_mask";
  maskConfidence?: number;
  maskMode?: string;
  capLabel?: "cap" | "no_cap";
  capConfidence?: number;
  capMode?: string;
};
type DetectResponse = { faces: FaceDetection[]; detector: string; image_size: number[] };

const messages = {
  fr: {
    nav: "Analyse", workflowNav: "Notre méthode", local: "Traitement local", eyebrow: "VISION ASSISTÉE · CONTRÔLE PRÉOPÉRATOIRE",
    headline: "Un regard attentif,", headlineAccent: "avant chaque intervention.", intro: "Repérez les visages et vérifiez le port de la coiffe chirurgicale à partir d’une image, dans une interface claire et guidée.", noteOne: "Détection des visages", noteTwo: "Analyse guidée", step: "ÉTAPE", uploadTitle: "Ajouter une image", formats: "JPG · PNG · WEBP", drop: "Déposez votre image ici", or: "ou parcourez vos fichiers", browse: "Choisir une image", ready: "Image prête à analyser", change: "Modifier", analyze: "Lancer l’analyse", analyzing: "Analyse en cours…", single: "Une image à la fois · JPG, PNG ou WEBP", privacy: "Image traitée localement par vos services.", results: "Résultats de l’analyse", waiting: "PRÊT À ANALYSER", processing: "ANALYSE EN COURS", finished: "ANALYSE TERMINÉE", review: "À VÉRIFIER", emptyTitle: "Votre analyse apparaîtra ici", emptyCopy: "Ajoutez une photo pour lancer la détection du visage et l’analyse de la coiffe.", medicalTitle: "Analyse de l’image", medicalCopy: "Le système repère les visages, puis vérifie chaque zone détectée.", detecting: "Détection des visages", classifying: "Analyse du masque et de la coiffe", noFace: "Aucun visage détecté", noFaceCopy: "Essayez une image plus nette, avec le visage visible de face.", face: "Visage", zoom: "Zoom", mask: "Masque", maskPresent: "Masque détecté", maskMissing: "Masque absent ou mal porté", cap: "Coiffe détectée", noCap: "Coiffe non détectée", verifying: "Vérification en cours…", mock: "Résultat simulé", mockText: "Le service de coiffe est en mode simulation ; ce résultat ne vient pas du modèle entraîné.", needsReview: "Vérification requise", noCapSummary: "Une coiffe n’a pas été détectée sur au moins un visage.", capSummary: "Coiffe détectée", capSummaryDetail: "Masque et coiffe détectés sur chaque visage.", overallTitle: "VERDICT GLOBAL", validPerson: "OUI · PERSONNE VALIDÉE", invalidPerson: "NON · PERSONNE NON VALIDÉE", verdictNote: "Les deux équipements doivent être détectés sur chaque visage.", invalidReason: "Masque ou coiffe absent sur au moins un visage.", noFaceVerdict: "Aucun visage détecté · personne non validée.", maskClassifier: "Masque", detector: "Détecteur", classifier: "Coiffe", disclaimer: "Outil de démonstration · Le résultat doit être confirmé par un professionnel.", workflowTitle: "De l’image au résultat, en trois étapes.", workflowCopy: "Un parcours simple, pensé pour rendre chaque étape lisible.", stageUpload: "Importer", stageUploadCopy: "Choisissez une image nette.", stageFace: "Détecter", stageFaceCopy: "Le modèle de la personne 1 encadre les visages.", stageCap: "Vérifier", stageCapCopy: "Le service de coiffe analyse chaque visage.", footer: "Projet de vision par ordinateur", top: "Retour en haut", imageError: "Choisissez une image JPG, PNG ou WEBP.", detectError: "La détection n’a pas abouti.", classifyError: "La classification de la coiffe a échoué.", genericError: "Une erreur est survenue pendant l’analyse.", noDetector: "Détecteur injoignable. Vérifiez le service de la personne 1 sur le port 8001.", noClassifier: "Service de coiffe injoignable. Vérifiez le service sur le port 8003.", maskError: "Service masque injoignable. Vérifiez le service sur le port 8004.", theme: "Changer le thème", language: "Langue", light: "Clair", dark: "Sombre", online: "Services IA connectés", offline: "Services à démarrer", checking: "Vérification des services", uploadAlt: "Aperçu de l’image sélectionnée",
  },
  en: {
    nav: "Analysis", workflowNav: "Our process", local: "Local processing", eyebrow: "ASSISTED VISION · PRE-OPERATIVE CHECK", headline: "A closer look,", headlineAccent: "before every procedure.", intro: "Detect faces and check surgical cap coverage from an image through a clear, guided interface.", noteOne: "Face detection", noteTwo: "Guided analysis", step: "STEP", uploadTitle: "Add an image", formats: "JPG · PNG · WEBP", drop: "Drop your image here", or: "or browse your files", browse: "Choose an image", ready: "Image ready to analyze", change: "Change", analyze: "Start analysis", analyzing: "Analyzing…", single: "One image at a time · JPG, PNG or WEBP", privacy: "Image processed locally by your services.", results: "Analysis results", waiting: "READY TO ANALYZE", processing: "ANALYSIS IN PROGRESS", finished: "ANALYSIS COMPLETE", review: "REVIEW NEEDED", emptyTitle: "Your results will appear here", emptyCopy: "Add a photo to detect faces and analyze cap coverage.", medicalTitle: "Analyzing image", medicalCopy: "Faces are detected first, then each detected region is checked.", detecting: "Detecting faces", classifying: "Checking mask and cap", noFace: "No face detected", noFaceCopy: "Try a clearer image with a visible, front-facing face.", face: "Face", zoom: "Zoom", mask: "Mask", maskPresent: "Mask detected", maskMissing: "Mask missing or worn incorrectly", cap: "Cap detected", noCap: "No cap detected", verifying: "Checking…", mock: "Simulated result", mockText: "The cap service is in simulation mode; this result is not from the trained model.", needsReview: "Review needed", noCapSummary: "A cap was not detected on at least one face.", capSummary: "Cap detected", capSummaryDetail: "Mask and cap were detected on every face.", overallTitle: "OVERALL VERDICT", validPerson: "YES · PERSON VALIDATED", invalidPerson: "NO · PERSON NOT VALIDATED", verdictNote: "Both items must be detected on every face.", invalidReason: "A mask or cap is missing on at least one face.", noFaceVerdict: "No face detected · person not validated.", maskClassifier: "Mask model", detector: "Detector", classifier: "Cap model", disclaimer: "Research demo · A professional should confirm this result.", workflowTitle: "From image to result in three steps.", workflowCopy: "A simple process that makes every step easy to follow.", stageUpload: "Upload", stageUploadCopy: "Choose a clear image.", stageFace: "Detect", stageFaceCopy: "Person 1’s model outlines each face.", stageCap: "Check", stageCapCopy: "The cap service checks each detected face.", footer: "Computer vision project", top: "Back to top", imageError: "Choose a JPG, PNG or WEBP image.", detectError: "Face detection could not be completed.", classifyError: "Cap classification failed.", genericError: "Something went wrong during analysis.", noDetector: "Face detector unavailable. Check Person 1’s service on port 8001.", noClassifier: "Cap service unavailable. Check the service on port 8003.", maskError: "Mask service unavailable. Check the service on port 8004.", theme: "Change theme", language: "Language", light: "Light", dark: "Dark", online: "AI services connected", offline: "Start required services", checking: "Checking services", uploadAlt: "Selected image preview",
  },
  ar: {
    nav: "التحليل", workflowNav: "طريقة العمل", local: "معالجة محلية", eyebrow: "رؤية حاسوبية · فحص ما قبل العملية", headline: "فحص أدقّ،", headlineAccent: "قبل كل تدخّل.", intro: "اكشف الوجوه وتحقّق من ارتداء غطاء الرأس الجراحي انطلاقًا من صورة، عبر واجهة واضحة وسهلة.", noteOne: "كشف الوجوه", noteTwo: "تحليل موجّه", step: "المرحلة", uploadTitle: "إضافة صورة", formats: "JPG · PNG · WEBP", drop: "أفلت الصورة هنا", or: "أو اخترها من ملفاتك", browse: "اختيار صورة", ready: "الصورة جاهزة للتحليل", change: "تغيير", analyze: "بدء التحليل", analyzing: "جارٍ التحليل…", single: "صورة واحدة في كل مرة · JPG أو PNG أو WEBP", privacy: "تُعالج الصورة محليًا عبر خدماتك.", results: "نتائج التحليل", waiting: "جاهز للتحليل", processing: "التحليل جارٍ", finished: "اكتمل التحليل", review: "يلزم التحقق", emptyTitle: "ستظهر النتائج هنا", emptyCopy: "أضف صورة لبدء كشف الوجوه وتحليل غطاء الرأس.", medicalTitle: "تحليل الصورة", medicalCopy: "يجري كشف الوجوه أولًا، ثم فحص كل منطقة مكتشفة.", detecting: "كشف الوجوه", classifying: "فحص الكمامة وغطاء الرأس", noFace: "لم يُكتشف أي وجه", noFaceCopy: "جرّب صورة أوضح يظهر فيها الوجه من الأمام.", face: "الوجه", zoom: "تكبير", mask: "الكمامة", maskPresent: "تم رصد الكمامة", maskMissing: "الكمامة مفقودة أو مرتداة بشكل غير صحيح", cap: "تم اكتشاف الغطاء", noCap: "لم يتم اكتشاف الغطاء", verifying: "جارٍ التحقق…", mock: "نتيجة تجريبية", mockText: "خدمة غطاء الرأس في وضع المحاكاة؛ النتيجة ليست من النموذج المدرّب.", needsReview: "يلزم التحقق", noCapSummary: "لم يتم اكتشاف غطاء على وجه واحد على الأقل.", capSummary: "تم اكتشاف الغطاء", capSummaryDetail: "تم رصد الكمامة والغطاء على جميع الوجوه.", overallTitle: "النتيجة الإجمالية", validPerson: "نعم · الشخص مقبول", invalidPerson: "لا · الشخص غير مقبول", verdictNote: "يجب رصد العنصرين على كل وجه.", invalidReason: "الكمامة أو الغطاء غير موجود على وجه واحد على الأقل.", noFaceVerdict: "لم يتم رصد وجه · الشخص غير مقبول.", maskClassifier: "نموذج الكمامة", detector: "الكاشف", classifier: "نموذج الغطاء", disclaimer: "نسخة تجريبية بحثية · يجب أن يؤكد مختص النتيجة.", workflowTitle: "من الصورة إلى النتيجة، في ثلاث مراحل.", workflowCopy: "خطوات واضحة تجعل عملية الفحص سهلة المتابعة.", stageUpload: "استيراد", stageUploadCopy: "اختر صورة واضحة.", stageFace: "الكشف", stageFaceCopy: "يحدّد نموذج الشخص الأول الوجوه بإطارات.", stageCap: "التحقق", stageCapCopy: "تفحص خدمة الغطاء كل وجه مكتشف.", footer: "مشروع رؤية حاسوبية", top: "العودة إلى الأعلى", imageError: "اختر صورة بصيغة JPG أو PNG أو WEBP.", detectError: "تعذّر إكمال كشف الوجوه.", classifyError: "تعذّر تصنيف غطاء الرأس.", genericError: "حدث خطأ أثناء التحليل.", noDetector: "كاشف الوجه غير متاح. تحقق من خدمة الشخص الأول على المنفذ 8001.", noClassifier: "خدمة غطاء الرأس غير متاحة. تحقق من الخدمة على المنفذ 8003.", maskError: "خدمة الكمامة غير متاحة. تحقق من المنفذ 8004.", theme: "تغيير المظهر", language: "اللغة", light: "فاتح", dark: "داكن", online: "خدمات الذكاء الاصطناعي متصلة", offline: "شغّل الخدمات المطلوبة", checking: "جارٍ فحص الخدمات", uploadAlt: "معاينة الصورة المحددة",
  },
} satisfies Record<Language, Record<string, string>>;

function ShieldMark() {
  return <svg viewBox="0 0 40 40" aria-hidden="true" className="brand-mark"><path d="M20 3.8 33 9v9.5c0 8.3-5.2 14.7-13 18-7.8-3.3-13-9.7-13-18V9l13-5.2Z" fill="currentColor"/><path d="m13.8 20.2 4.1 4.1 8.5-9" fill="none" stroke="white" strokeWidth="2.7" strokeLinecap="round" strokeLinejoin="round"/></svg>;
}

function SparkleMark() {
  return <svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none"><path d="M12 2.5 14.4 9.6 21.5 12l-7.1 2.4L12 21.5l-2.4-7.1L2.5 12l7.1-2.4L12 2.5Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round"/><path d="m19 2 .8 2.2L22 5l-2.2.8L19 8l-.8-2.2L16 5l2.2-.8L19 2Z" fill="currentColor"/></svg>;
}

function cropRegion(bitmap: ImageBitmap, box: number[], sidePadding: number, topPadding: number, bottomPadding: number) {
  const [x, y, width, height] = box;
  const clamp = (value: number, max: number) => Math.min(Math.max(value, 0), max);
  const x0 = Math.floor(clamp(x - sidePadding * width, bitmap.width - 1));
  const y0 = Math.floor(clamp(y - topPadding * height, bitmap.height - 1));
  const x1 = Math.max(x0 + 1, Math.ceil(clamp(x + (1 + sidePadding) * width, bitmap.width)));
  const y1 = Math.max(y0 + 1, Math.ceil(clamp(y + bottomPadding * height, bitmap.height)));
  const canvas = document.createElement("canvas");
  canvas.width = x1 - x0;
  canvas.height = y1 - y0;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Could not prepare the face crop.");
  context.drawImage(bitmap, x0, y0, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
  return new Promise<Blob>((resolve, reject) => canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("Could not create the face crop.")), "image/jpeg", 0.95));
}

function cropHead(bitmap: ImageBitmap, box: number[], includeCap = false) {
  return includeCap
    ? cropRegion(bitmap, box, 0.2, 1.0, 1.15)
    : cropRegion(bitmap, box, 0.1, 0.4, 1.0);
}

function Icon({ name }: { name: "sun" | "moon" | "upload" | "arrow" | "check" | "face" | "cap" | "shield" }) {
  const paths = {
    sun: <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/></>,
    moon: <path d="M20.2 15.6A8.6 8.6 0 0 1 8.4 3.8 8.7 8.7 0 1 0 20.2 15.6Z"/>,
    upload: <><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/><path d="M4 15.5v3A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5v-3"/></>,
    arrow: <><path d="M5 12h14"/><path d="m13 6 6 6-6 6"/></>,
    check: <path d="m5 12.5 4.2 4.2L19.5 6.5"/>,
    face: <><path d="M8 4H5a1 1 0 0 0-1 1v3m12-4h3a1 1 0 0 1 1 1v3M4 16v3a1 1 0 0 0 1 1h3m12-4v3a1 1 0 0 1-1 1h-3"/><circle cx="12" cy="10" r="2.2"/><path d="M8.5 17c.6-1.8 1.8-2.7 3.5-2.7s2.9.9 3.5 2.7"/></>,
    cap: <><path d="M3 13.5 11 6a1.5 1.5 0 0 1 2 0l8 7.5-8 2.8a3 3 0 0 1-2 0L3 13.5Z"/><path d="M5.5 14.4v3.1c3.7 2.1 9.3 2.1 13 0v-3.1"/></>,
    shield: <><path d="M12 3 19 6v5c0 4.7-2.8 8.1-7 10-4.2-1.9-7-5.3-7-10V6l7-3Z"/><path d="m9 11.5 2 2 4-4"/></>,
  };
  return <svg viewBox="0 0 24 24" aria-hidden="true" className="icon" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{paths[name]}</svg>;
}

export default function Home() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [faceZooms, setFaceZooms] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [stage, setStage] = useState<"detecting" | "mask" | "cap">("detecting");
  const [detector, setDetector] = useState("");
  const [faces, setFaces] = useState<FaceResult[]>([]);
  const [error, setError] = useState("");
  const [complete, setComplete] = useState(false);
  const [language, setLanguage] = useState<Language>("fr");
  const [theme, setTheme] = useState<Theme>("light");
  const [preferencesLoaded, setPreferencesLoaded] = useState(false);
  const [imageSize, setImageSize] = useState<[number, number]>([0, 0]);
  const t = messages[language];
  const isRtl = language === "ar";

  useEffect(() => {
    const savedLanguage = localStorage.getItem("surgiguard-language");
    const savedTheme = localStorage.getItem("surgiguard-theme");
    if (savedLanguage === "fr" || savedLanguage === "en" || savedLanguage === "ar") setLanguage(savedLanguage);
    if (savedTheme === "light" || savedTheme === "dark") setTheme(savedTheme);
    setPreferencesLoaded(true);
  }, []);

  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dir = isRtl ? "rtl" : "ltr";
    document.documentElement.dataset.theme = theme;
    if (preferencesLoaded) {
      localStorage.setItem("surgiguard-language", language);
      localStorage.setItem("surgiguard-theme", theme);
    }
  }, [language, theme, isRtl, preferencesLoaded]);

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);
  useEffect(() => () => { faceZooms.forEach((url) => URL.revokeObjectURL(url)); }, [faceZooms]);

  function selectFile(nextFile?: File) {
    if (!nextFile) return;
    if (!nextFile.type.startsWith("image/")) { setError(t.imageError); return; }
    setPreview((current) => { if (current) URL.revokeObjectURL(current); return URL.createObjectURL(nextFile); });
    setImageSize([0, 0]);
    setFaceZooms([]);
    setFile(nextFile);
    setFaces([]);
    setFaceZooms([]);
    setDetector("");
    setError("");
    setComplete(false);
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    selectFile(event.target.files?.[0]);
    event.target.value = "";
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    selectFile(event.dataTransfer.files?.[0]);
  }

  async function analyze() {
    if (!file || loading) return;
    setLoading(true);
    setStage("detecting");
    setError("");
    setFaces([]);
    setFaceZooms([]);
    setComplete(false);
    let bitmap: ImageBitmap | undefined;
    let maskFailed = false;
    let capFailed = false;
    try {
      const detectForm = new FormData();
      detectForm.append("file", file);
      const detectionResponse = await fetch("/api/detect", { method: "POST", body: detectForm });
      const detection = await detectionResponse.json() as DetectResponse & { detail?: string };
      if (!detectionResponse.ok) throw new Error(detection.detail ?? t.detectError);
      setDetector(detection.detector);
      if (!detection.faces?.length) { setComplete(true); return; }

      bitmap = await createImageBitmap(file);
      setFaces(detection.faces.map((face) => ({ ...face })));
      const zoomUrls: string[] = [];
      for (let index = 0; index < detection.faces.length; index += 1) {
        const zoomCrop = await cropHead(bitmap, detection.faces[index].box, true);
        zoomUrls.push(URL.createObjectURL(zoomCrop));
        setStage("mask");
        try {
          const faceCrop = await cropRegion(bitmap, detection.faces[index].box, 0.1, 0.1, 0.1);
          const maskForm = new FormData();
          maskForm.append("file", faceCrop, "face-" + (index + 1) + "-mask.jpg");
          const maskResponse = await fetch("/api/mask-classify", { method: "POST", body: maskForm });
          const maskPrediction = await maskResponse.json() as { label?: "mask" | "no_mask"; confidence?: number; mode?: string; detail?: string };
          if (!maskResponse.ok) throw new Error("MASK_SERVICE");
          setFaces((current) => current.map((face, faceIndex) => faceIndex === index
            ? { ...face, maskLabel: maskPrediction.label, maskConfidence: maskPrediction.confidence, maskMode: maskPrediction.mode }
            : face));
        } catch {
          maskFailed = true;
        }

        setStage("cap");
        try {
          const headCrop = await cropRegion(bitmap, detection.faces[index].box, 0.1, 0.4, 0.0);
          const classifyForm = new FormData();
          classifyForm.append("file", headCrop, "face-" + (index + 1) + "-head.jpg");
          const classifyResponse = await fetch("/api/classify", { method: "POST", body: classifyForm });
          const prediction = await classifyResponse.json() as { label?: "cap" | "no_cap"; confidence?: number; mode?: string; detail?: string };
          if (!classifyResponse.ok) throw new Error("CAP_SERVICE");
          setFaces((current) => current.map((face, faceIndex) => faceIndex === index
            ? { ...face, capLabel: prediction.label, capConfidence: prediction.confidence, capMode: prediction.mode }
            : face));
        } catch {
          capFailed = true;
        }
      }
      setFaceZooms(zoomUrls);
      setComplete(true);
      if (maskFailed || capFailed) {
        setError([maskFailed ? t.maskError : "", capFailed ? t.noClassifier : ""].filter(Boolean).join(" "));
      }
    } catch (cause) {
      const code = cause instanceof Error ? cause.message : "";
      setError(code === "MASK_SERVICE" ? t.maskError : code === "CAP_SERVICE" ? t.noClassifier : code.includes("port 8001") ? t.noDetector : code || t.genericError);
    } finally {
      bitmap?.close();
      setLoading(false);
    }
  }

  const missingEquipment = faces.some((face) => face.maskLabel === "no_mask" || face.capLabel === "no_cap");
  const allEquipmentDetected = faces.length > 0 && faces.every((face) => face.maskLabel === "mask" && face.capLabel === "cap");
  const mockResult = faces.some((face) => face.maskMode === "mock" || face.capMode === "mock");
  const statusText = loading ? t.processing : complete ? (allEquipmentDetected ? t.finished : t.review) : t.waiting;

  return (
    <main className="site-shell" data-theme={theme} dir={isRtl ? "rtl" : "ltr"}>
      <div className="ambient ambient-one" aria-hidden="true"/><div className="ambient ambient-two" aria-hidden="true"/>
      <header className="topbar settings-bar">
        <div className="header-controls">
          <label className="language-control"><span className="sr-only">{t.language}</span><select aria-label={t.language} value={language} onChange={(event) => setLanguage(event.target.value as Language)}><option value="fr">FR</option><option value="en">EN</option><option value="ar">ع</option></select></label>
          <button className="theme-toggle" type="button" aria-label={t.theme} title={t.theme} onClick={() => setTheme((current) => current === "light" ? "dark" : "light")}><Icon name={theme === "light" ? "moon" : "sun"}/></button>
        </div>
      </header>

      <section className="hero hero-centered" id="top">
        <div className="hero-copy"><h1>{t.headline}<br/><span>{t.headlineAccent}</span></h1></div>
      </section>

      <section className="workspace" id="analysis" aria-label={t.nav}>
        <article className="panel upload-panel">
          <div className="panel-heading"><div><span className="step-label">{t.step} 01</span><h2>{t.uploadTitle}</h2></div><span className="format-pill">{t.formats}</span></div>
          <div className={`drop-zone ${dragging ? "drop-zone-active" : ""} ${preview ? "has-preview" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
            {preview ? <div className="preview-wrap">
              <div className="preview-image-stage">
                <img className="image-preview" src={preview} alt={t.uploadAlt} onLoad={(event) => setImageSize([event.currentTarget.naturalWidth, event.currentTarget.naturalHeight])}/>
                {faces.length > 0 && imageSize[0] > 0 && <svg className="face-overlay" viewBox={`0 0 ${imageSize[0]} ${imageSize[1]}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label={t.noteOne}>{faces.map((face, index) => <g className="face-frame" key={`${face.box.join("-")}-${index}`}><rect x={face.box[0]} y={face.box[1]} width={face.box[2]} height={face.box[3]} rx={Math.max(4, face.box[2] * 0.025)}/><rect className="frame-label-bg" x={face.box[0]} y={Math.max(0, face.box[1] - Math.max(28, face.box[3] * 0.11))} width={Math.max(94, face.box[2] * 0.48)} height={Math.max(24, face.box[3] * 0.1)} rx="5"/><text x={face.box[0] + 9} y={Math.max(17, face.box[1] - Math.max(12, face.box[3] * 0.055))}>{`${t.face} ${index + 1} · ${Math.round(face.score * 100)}%`}</text><title>{`${t.face} ${index + 1} · ${Math.round(face.score * 100)}%`}</title></g>)}</svg>}
                <div className="preview-shade"/><div className="preview-caption"><span className="caption-ready-dot"/>{t.ready}</div><button className="change-image" type="button" onClick={() => inputRef.current?.click()}>{t.change}</button>
              </div>
            </div> : <div className="empty-upload"><div className="upload-icon-wrap"><Icon name="upload"/></div><p className="drop-title">{t.drop}</p><p className="drop-subtitle">{t.or}</p><button className="browse-button" type="button" onClick={() => inputRef.current?.click()}>{t.browse}<Icon name="arrow"/></button><p className="privacy-note"><Icon name="shield"/>{t.privacy}</p></div>}
            <input ref={inputRef} className="visually-hidden" type="file" accept="image/jpeg,image/png,image/webp" onChange={onFileChange}/>
          </div>
          {error && <div className="error-message" role="alert"><span className="error-mark">!</span>{error}</div>}
          <button className="analyze-button" type="button" onClick={analyze} disabled={!file || loading}>{loading ? <><span className="spinner"/>{t.analyzing}</> : <>{t.analyze}<Icon name="arrow"/></>}</button>
          {faceZooms.length > 0 && <div className="face-zoom-list">{faceZooms.map((url, index) => <div className="face-zoom-card" key={`${url}-${index}`}><img src={url} alt={`${t.face} ${index + 1} · ${t.zoom.toLowerCase()}`}/><span><i className="zoom-live-dot"/>{`${t.face} ${index + 1} · ${t.zoom.toLowerCase()}`}</span></div>)}</div>}
          <div className="upload-footer"><span>{t.single}</span><span className="privacy-lock"><Icon name="shield"/>{t.local}</span></div>
        </article>

        <article className="panel result-panel" aria-live="polite">
          <div className="panel-heading"><div><span className="step-label">{t.step} 02</span><h2>{t.results}</h2></div><span className={`result-status ${complete ? (allEquipmentDetected ? "status-done" : "status-review") : loading ? "status-loading" : "status-wait"}`}><span className="status-dot"/>{statusText}</span></div>
          {!complete && !loading && !faces.length && <div className="result-empty"><div className="medical-emblem"><div className="emblem-ring ring-one"/><div className="emblem-ring ring-two"/><div className="emblem-core"><Icon name="face"/></div><span className="emblem-spark spark-one"/><span className="emblem-spark spark-two"/></div><h3>{t.emptyTitle}</h3><p>{t.emptyCopy}</p><div className="empty-indicators"><span/><span/><span/></div></div>}
          {loading && <div className="medical-loading"><div className="loading-art"><div className="loading-orbit orbit-a"/><div className="loading-orbit orbit-b"/><div className="loading-core"><Icon name={stage === "detecting" ? "face" : stage === "mask" ? "shield" : "cap"}/></div><span className="loading-beam"/></div><div className="loading-copy"><span className="loading-kicker"><span/>{t.local}</span><h3>{t.medicalTitle}</h3><p>{t.medicalCopy}</p></div><div className="analysis-steps"><div className={`analysis-step ${stage === "detecting" ? "step-current" : "step-complete"}`}><span className="analysis-step-mark">{stage === "detecting" ? <span className="mini-spinner"/> : <Icon name="check"/>}</span><span>{t.detecting}</span></div><span className="analysis-link"/><div className={`analysis-step ${stage !== "detecting" ? "step-current" : ""}`}><span className="analysis-step-mark">{stage !== "detecting" ? <span className="mini-spinner"/> : <Icon name="cap"/>}</span><span>{t.classifying}</span></div></div><div className="progress-track"><span/></div></div>}
          {complete && faces.length === 0 && <div className="no-face-state"><div className="no-face-icon"><Icon name="face"/></div><h3>{t.noFace}</h3><p>{t.noFaceCopy}</p><div className="overall-verdict verdict-invalid"><span className="verdict-mark"><Icon name="face"/></span><span className="verdict-copy"><span className="verdict-kicker">{t.overallTitle}</span><strong>{t.invalidPerson}</strong><small>{t.noFaceVerdict}</small></span></div></div>}
          {faces.length > 0 && <div className="face-results">
            <div className="detector-note"><span className="live-dot"/>{t.detector}: <strong>{detector || "—"}</strong>{faces.some((face) => face.maskMode) && <><span className="note-separator"/>{t.maskClassifier}: <strong>{faces.find((face) => face.maskMode)?.maskMode}</strong></>}{faces.some((face) => face.capMode) && <><span className="note-separator"/>{t.classifier}: <strong>{faces.find((face) => face.capMode)?.capMode}</strong></>}</div>
            {faces.map((face, index) => <section className="face-result-card" key={`${face.box.join("-")}-${index}`}>
              <div className="face-card-heading"><span className="face-icon"><Icon name="face"/></span><strong>{t.face} {index + 1}</strong><span className="confidence">{Math.round(face.score * 100)}% · {t.detector}</span></div>
              <div className="equipment-results">
                <div className={`equipment-result ${face.maskLabel === "mask" ? "equipment-ok" : face.maskLabel === "no_mask" ? "equipment-review" : "equipment-pending"}`}><span className="equipment-label">{t.mask}</span><strong>{face.maskLabel === "mask" ? t.maskPresent : face.maskLabel === "no_mask" ? t.maskMissing : t.verifying}</strong><small>{face.maskConfidence !== undefined ? `${Math.round(face.maskConfidence * 100)}%` : "—"}</small></div>
                <div className={`equipment-result ${face.capLabel === "cap" ? "equipment-ok" : face.capLabel === "no_cap" ? "equipment-review" : "equipment-pending"}`}><span className="equipment-label">{t.classifier}</span><strong>{face.capLabel === "cap" ? t.cap : face.capLabel === "no_cap" ? t.noCap : t.verifying}</strong><small>{face.capConfidence !== undefined ? `${Math.round(face.capConfidence * 100)}%` : "—"}</small></div>
              </div>
            </section>)}
            {complete && <div className={`overall-verdict ${allEquipmentDetected ? "verdict-valid" : "verdict-invalid"}`}><span className="verdict-mark"><Icon name={allEquipmentDetected ? "check" : "face"}/></span><span className="verdict-copy"><span className="verdict-kicker">{t.overallTitle}</span><strong>{allEquipmentDetected ? t.validPerson : t.invalidPerson}</strong><small>{mockResult ? t.mockText : allEquipmentDetected ? t.verdictNote : t.invalidReason}</small></span>{mockResult && <span className="verdict-simulated">{t.mock}</span>}</div>}
          </div>}
          <div className="result-disclaimer"><Icon name="shield"/>{t.disclaimer}</div>
        </article>
      </section>

      <footer className="footer"><a className="footer-brand" href="#top"><ShieldMark/>SurgiGuard</a><span>{t.footer} · 2026</span><a className="back-top" href="#top">{t.top}<Icon name="arrow"/></a></footer>
    </main>
  );
}

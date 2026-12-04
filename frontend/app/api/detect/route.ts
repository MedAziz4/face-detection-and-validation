import { NextResponse } from "next/server";

export const runtime = "nodejs";

export async function POST(request: Request) {
  try {
    const incoming = await request.formData();
    const file = incoming.get("file");
    if (!(file instanceof File)) {
      return NextResponse.json({ detail: "Veuillez joindre une image." }, { status: 400 });
    }

    const form = new FormData();
    form.append("file", file, file.name);
    const upstreamUrl = process.env.DETECTOR_API_URL ?? "http://127.0.0.1:8001/detect";
    const response = await fetch(upstreamUrl, { method: "POST", body: form, cache: "no-store" });
    const payload = await response.json().catch(() => ({ detail: "Réponse invalide du détecteur." }));
    return NextResponse.json(payload, { status: response.status });
  } catch {
    return NextResponse.json(
      { detail: "Détecteur injoignable. Vérifiez que le service de la personne 1 tourne sur le port 8001." },
      { status: 502 },
    );
  }
}

import { NextResponse } from "next/server";

export const runtime = "nodejs";

export async function POST(request: Request) {
  try {
    const incoming = await request.formData();
    const file = incoming.get("file");
    if (!(file instanceof File)) {
      return NextResponse.json({ detail: "No face crop received." }, { status: 400 });
    }

    const form = new FormData();
    form.append("file", file, file.name);
    const upstreamUrl = process.env.MASK_CLASSIFIER_API_URL ?? "http://127.0.0.1:8002/predict";
    const response = await fetch(upstreamUrl, { method: "POST", body: form, cache: "no-store" });
    const payload = await response.json().catch(() => ({ detail: "Invalid response from mask classifier." }));
    if (!response.ok) return NextResponse.json(payload, { status: response.status });

    const healthUrl = new URL(upstreamUrl);
    healthUrl.pathname = healthUrl.pathname.replace(/\/predict\/?$/, "/health");
    const healthResponse = await fetch(healthUrl, { cache: "no-store" }).catch(() => null);
    const health = healthResponse?.ok ? await healthResponse.json().catch(() => ({})) : {};
    return NextResponse.json({ ...payload, mode: health.mode ?? "unknown" }, { status: response.status });
  } catch {
    return NextResponse.json(
      { detail: "Mask classifier unavailable. Check the real model service on port 8002." },
      { status: 502 },
    );
  }
}

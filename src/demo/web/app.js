// Oberfläche des Demonstrators: Foto laden, Schildmast umrahmen (oder vom YOLO-Detektor finden lassen),
// Ausschnitt an /api/erkennen schicken.
"use strict";

const $ = (id) => document.getElementById(id);
const leinwand = $("leinwand");
const ctx = leinwand.getContext("2d");
const buehne = $("buehne");

let foto = null;        // geladenes Bild (HTMLImageElement)
let massstab = 1;       // Bildpixel -> Leinwandpixel
let rahmen = null;      // Auswahl in Bildpixeln {x, y, w, h}
let start = null;       // Startpunkt beim Ziehen
let label = null;       // Label des gewählten Testbeispiels (sonst null)
let labelRahmen = null; // geprüfter Mast des Beispiels; das Label gilt nur für diesen Rahmen
let funde = [];         // vom Detektor gefundene Rahmen in Bildpixeln {x, y, w, h, score}
let detektor = false;   // meldet /api/info, ob der YOLO-Detektor geladen ist

const prozent = (p) => `${Math.round(p * 100)} %`;

// ---------------------------------------------------------------- Foto laden und zeichnen
let ladeNr = 0;         // nur das zuletzt angeforderte Foto wird übernommen

function ladeFoto(url) {
  const nr = ++ladeNr;
  return new Promise((fertig, fehler) => {
    const img = new Image();
    img.onload = () => {
      if (nr !== ladeNr) { fertig(); return; }           // überholt: ein neueres Foto wurde angefordert
      foto = img;
      rahmen = null;
      funde = [];
      $("fund-info").hidden = true;
      buehne.classList.remove("leer");
      zeichneNeu();
      $("erkennen").disabled = false;
      $("zuruecksetzen").disabled = false;
      $("finden").disabled = !detektor;
      fertig();
    };
    img.onerror = fehler;
    img.src = url;
  });
}

function zeichneNeu() {
  if (!foto) return;
  const breite = buehne.clientWidth, hoehe = buehne.clientHeight;
  massstab = Math.min(breite / foto.naturalWidth, hoehe / foto.naturalHeight, 4);
  leinwand.width = Math.round(foto.naturalWidth * massstab);
  leinwand.height = Math.round(foto.naturalHeight * massstab);
  ctx.drawImage(foto, 0, 0, leinwand.width, leinwand.height);
  zeichneFunde();
  if (rahmen) {
    const r = { x: rahmen.x * massstab, y: rahmen.y * massstab, w: rahmen.w * massstab, h: rahmen.h * massstab };
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";                         // außerhalb der Auswahl abdunkeln
    ctx.fillRect(0, 0, leinwand.width, r.y);
    ctx.fillRect(0, r.y + r.h, leinwand.width, leinwand.height - r.y - r.h);
    ctx.fillRect(0, r.y, r.x, r.h);
    ctx.fillRect(r.x + r.w, r.y, leinwand.width - r.x - r.w, r.h);
    ctx.strokeStyle = "#00a8a3";
    ctx.lineWidth = 2;
    ctx.strokeRect(r.x, r.y, r.w, r.h);
  }
}

// Gefundene Rahmen gestrichelt mit Score; der gewählte wird danach wie ein Hand-Rahmen hervorgehoben.
function zeichneFunde() {
  ctx.save();
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.font = "600 12px system-ui, sans-serif";
  funde.forEach((f) => {
    const x = f.x * massstab, y = f.y * massstab, w = f.w * massstab, h = f.h * massstab;
    ctx.strokeStyle = "#ffd400";
    ctx.strokeRect(x, y, w, h);
    const text = `${Math.round(f.score * 100)} %`;
    const tb = ctx.measureText(text).width + 8;
    const ty = y >= 18 ? y - 18 : y;
    ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
    ctx.fillRect(x, ty, tb, 18);
    ctx.fillStyle = "#ffd400";
    ctx.fillText(text, x + 4, ty + 13);
  });
  ctx.restore();
}

function fundUnter(p) {   // kleinster gefundener Rahmen unter dem Punkt (bei Überlappung der innere)
  const treffer = funde.filter((f) => p.x >= f.x && p.x <= f.x + f.w && p.y >= f.y && p.y <= f.y + f.h);
  return treffer.sort((a, b) => a.w * a.h - b.w * b.h)[0] || null;
}

// ---------------------------------------------------------------- Schildmast umrahmen
function bildpunkt(ev) {
  const b = leinwand.getBoundingClientRect();
  const x = (ev.clientX - b.left) * (leinwand.width / b.width) / massstab;
  const y = (ev.clientY - b.top) * (leinwand.height / b.height) / massstab;
  return { x: Math.max(0, Math.min(foto.naturalWidth, x)), y: Math.max(0, Math.min(foto.naturalHeight, y)) };
}

leinwand.addEventListener("pointerdown", (ev) => {
  if (!foto) return;
  leinwand.setPointerCapture(ev.pointerId);
  start = bildpunkt(ev);
});
leinwand.addEventListener("pointermove", (ev) => {
  if (!start) {
    if (foto && funde.length) leinwand.style.cursor = fundUnter(bildpunkt(ev)) ? "pointer" : "";
    return;
  }
  const p = bildpunkt(ev);
  rahmen = { x: Math.min(start.x, p.x), y: Math.min(start.y, p.y), w: Math.abs(p.x - start.x), h: Math.abs(p.y - start.y) };
  zeichneNeu();
});
leinwand.addEventListener("pointerup", (ev) => {
  const klick = !rahmen || rahmen.w < 8 || rahmen.h < 8;
  const punkt = start ? bildpunkt(ev) : null;
  start = null;
  if (klick) {
    rahmen = null;                                                  // ein Klick ist keine Auswahl ...
    const f = punkt && fundUnter(punkt);
    if (f) {                                                        // ... außer auf einen gefundenen Rahmen
      rahmen = { x: f.x, y: f.y, w: f.w, h: f.h };
      zeichneNeu();
      erkennen();
      return;
    }
  }
  zeichneNeu();
});
$("zuruecksetzen").addEventListener("click", () => { rahmen = null; zeichneNeu(); });
window.addEventListener("resize", zeichneNeu);

// Datei wählen oder hineinziehen
$("datei").addEventListener("change", (ev) => {
  const f = ev.target.files[0];
  if (f) { eigenesFoto(URL.createObjectURL(f)); }
});
["dragenter", "dragover"].forEach((t) => buehne.addEventListener(t, (ev) => { ev.preventDefault(); buehne.classList.add("ziehen"); }));
["dragleave", "drop"].forEach((t) => buehne.addEventListener(t, () => buehne.classList.remove("ziehen")));
buehne.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const f = ev.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) { eigenesFoto(URL.createObjectURL(f)); }
});

// ---------------------------------------------------------------- Schilder automatisch finden (YOLO)
async function finden() {
  const knopf = $("finden");
  knopf.disabled = true;
  $("fund-info").hidden = false;
  $("fund-info").textContent = "Suche Schildmasten …";
  try {
    const blob = await (await fetch(foto.src)).blob();              // ganzes Foto (Datei oder Beispiel)
    const form = new FormData();
    form.append("bild", blob, "foto.png");
    const res = await fetch("/api/finden", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const d = await res.json();
    const sx = foto.naturalWidth / d.breite, sy = foto.naturalHeight / d.hoehe;   // falls der Server anders dekodiert
    funde = d.rahmen.map((b) => ({ x: b.x0 * sx, y: b.y0 * sy, w: (b.x1 - b.x0) * sx, h: (b.y1 - b.y0) * sy, score: b.score }));
    rahmen = null;
    zeichneNeu();
    $("fund-info").textContent = funde.length
      ? `${funde.length} Schildmast${funde.length === 1 ? "" : "en"} gefunden – Rahmen anklicken zum Erkennen (oder selbst umrahmen).`
      : "Keine Schildmasten gefunden – bitte selbst umrahmen.";
  } catch (fehler) {
    $("fund-info").textContent = `Fehler bei der Suche: ${fehler.message}`;
  } finally {
    knopf.disabled = false;
  }
}
$("finden").addEventListener("click", finden);

// ---------------------------------------------------------------- Erkennen
function ausschnitt() {
  const r = rahmen || { x: 0, y: 0, w: foto.naturalWidth, h: foto.naturalHeight };
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(r.w));
  c.height = Math.max(1, Math.round(r.h));
  c.getContext("2d").drawImage(foto, r.x, r.y, r.w, r.h, 0, 0, c.width, c.height);
  return new Promise((ok) => c.toBlob(ok, "image/png"));
}

let vorschauUrl = null;

async function erkennen() {
  const knopf = $("erkennen");
  knopf.disabled = true;
  $("laedt").hidden = false;
  try {
    const blob = await ausschnitt();
    const form = new FormData();
    form.append("bild", blob, "ausschnitt.png");
    form.append("gradcam", $("gradcam").checked);
    form.append("ganzes_bild", !rahmen);                 // ohne Rahmen keine Texterkennung (Ladenschilder)
    const res = await fetch("/api/erkennen", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    if (vorschauUrl) URL.revokeObjectURL(vorschauUrl);
    vorschauUrl = URL.createObjectURL(blob);
    $("vorschau").src = vorschauUrl;
    zeigeErgebnis(await res.json());
  } catch (fehler) {
    $("fehler").textContent = `Fehler: ${fehler.message}`;
    $("fehler").hidden = false;
    $("leer").hidden = false;
    $("inhalt").hidden = true;
  } finally {
    knopf.disabled = false;
    $("laedt").hidden = true;
  }
}
$("erkennen").addEventListener("click", erkennen);

// ---------------------------------------------------------------- Ergebnis anzeigen
function element(tag, klasse, text) {
  const e = document.createElement(tag);
  if (klasse) e.className = klasse;
  if (text !== undefined) e.textContent = text;
  return e;
}

function balken(eintrag, erst) {
  const z = element("div", erst ? "balken erst" : "balken");
  z.append(element("span", "name", eintrag.name));
  const spur = element("span", "spur");
  const fuell = element("span", "fuell");
  fuell.style.width = `${(eintrag.p * 100).toFixed(1)}%`;
  spur.append(fuell);
  z.append(spur, element("span", "wert", prozent(eintrag.p)));
  return z;
}

function pillen(werte, klasse) {
  if (!werte.length) return element("span", "leer-wert", "–");
  const box = element("div", "pillen");
  box.append(...werte.map((w) => element("span", `pille ${klasse}`, w)));
  return box;
}

function zeigeErgebnis(e) {
  $("leer").hidden = true;
  $("fehler").hidden = true;
  $("inhalt").hidden = false;
  $("warnung").hidden = !e.unsicher;
  if (e.unsicher) {
    $("warnung").replaceChildren(element("b", "", "Unsicheres Ergebnis. "), document.createTextNode(e.gruende.join(" ") +
      (labelAktiv() ? "" : " Tipp: Rahmen eng um Hauptschild und alle Zusatzschilder ziehen.")));
  }

  $("hauptname").textContent = e.haupt[0].name;
  $("hauptp").textContent = prozent(e.haupt[0].p);
  const chips = e.zusatz.length
    ? e.zusatz.map((z) => { const c = element("span", "chip", z.name); c.append(element("span", "", prozent(z.p))); return c; })
    : [element("span", "chip keins", "kein Zusatzzeichen")];
  $("zusatz").replaceChildren(...chips);
  $("ocr").hidden = !e.ocr;
  if (e.ocr) $("ocr").textContent = `Texterkennung: „${e.ocr.text}“` + (e.ocr.klasse ? ` → ${e.ocr.klasse}` : " (nicht zugeordnet)");

  const r = e.regel;
  $("regeltext").textContent = r.text;
  const zeilen = [["gilt für", pillen(r.gilt_fuer, "gilt")],
                  ["ausgenommen", pillen(r.ausgenommen, "ausgenommen")],
                  ["nicht betroffen", pillen(r.nicht_betroffen, "nicht")]];
  r.bedingungen.forEach((b) => zeilen.push(["Bedingung", element("span", "", b)]));
  r.hinweise.forEach((h) => zeilen.push(["Hinweis", element("span", "", h)]));
  if (r.unklar.length) zeilen.push(["unklar", element("span", "", r.unklar.join(", "))]);
  $("regel").replaceChildren(...zeilen.flatMap(([k, inhalt]) => [element("span", "schluessel", k), inhalt]));

  $("camblock").hidden = !e.gradcam;
  if (e.gradcam) $("cam").src = e.gradcam;

  $("label").hidden = !labelAktiv();
  if (labelAktiv()) $("label").replaceChildren(element("b", "", "Label im Testsatz:"), document.createTextNode(label));

  $("haupt").replaceChildren(...e.haupt.map((h, i) => balken(h, i === 0)));
  $("vorhanden").textContent = `Zusatzschild ${e.zusatz_vorhanden >= 0.5 ? "erkannt" : "nicht erkannt"} (${prozent(e.zusatz_vorhanden)}); ein Zusatzzeichen zählt ab 50 %.`;
  $("knapp").textContent = e.zusatz_knapp.length
    ? "Knapp darunter: " + e.zusatz_knapp.map((z) => `${z.name} (${prozent(z.p)})`).join(", ")
    : "";
}

// ---------------------------------------------------------------- Beispiele und Modellinfo
function markiereBeispiel(knopf, text = null) {
  label = text;
  document.querySelectorAll(".beispiele button").forEach((b) => b.classList.toggle("aktiv", b === knopf));
}

async function ladeBeispiele() {
  const knopf = $("neue-beispiele");
  knopf.disabled = true;
  try {
    const liste = await (await fetch("/api/beispiele", { cache: "no-store" })).json();   // bei jedem Aufruf neu gezogen
    $("beispiele").replaceChildren(...liste.map((b) => {
      const k = element("button");
      k.title = b.label;
      const img = element("img");
      img.src = b.vorschau || b.url;         // ganzes Straßenfoto mit markiertem Mast, sonst der Ausschnitt
      img.alt = b.label;
      k.append(img);
      k.addEventListener("click", () => zeigeBeispiel(b, k));
      return k;
    }));
  } finally {
    knopf.disabled = false;
  }
}
$("neue-beispiele").addEventListener("click", ladeBeispiele);

// Label nur zeigen, solange der vorgewählte Mast des Beispiels erkannt wird (nicht bei eigenem Rahmen)
function labelAktiv() {
  if (!label) return false;
  if (!labelRahmen) return true;
  return Boolean(rahmen) && ["x", "y", "w", "h"].every((k) => Math.abs(rahmen[k] - labelRahmen[k]) < 1);
}

// Beispiel öffnen: ganzes Foto laden, den geprüften Mast als Rahmen vorwählen und erkennen
let beispielNr = 0;     // zählt Klicks; ein überholter Klick (Foto lädt noch) bricht ab

// eigenes Foto: ein noch ladendes Beispiel abbrechen, Label und Beispiel-Rahmen verwerfen
function eigenesFoto(url) {
  beispielNr++;
  labelRahmen = null;
  markiereBeispiel(null);
  ladeFoto(url);
}

async function zeigeBeispiel(b, knopf = null) {
  const nr = ++beispielNr;
  markiereBeispiel(knopf, null);
  labelRahmen = null;
  await ladeFoto(b.foto || b.url);
  if (nr !== beispielNr) return;                       // inzwischen wurde ein anderes Beispiel geklickt
  markiereBeispiel(knopf, b.label);
  if (b.foto) {
    const [x0, y0, x1, y1] = b.rahmen;
    rahmen = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    labelRahmen = { ...rahmen };
    zeichneNeu();
  }
  erkennen();
}

fetch("/api/info").then((r) => r.json()).then((i) => {
  $("modell").textContent = `Modell A · ResNet-18 · Epoche ${i.epoche} · ${i.n_haupt} Hauptschilder · ${i.n_zusatz} Zusatzzeichen` +
    (i.detektor ? " · YOLO-Detektor" : "");
  detektor = Boolean(i.detektor);
  $("finden").hidden = !detektor;
  $("finden").disabled = !detektor || !foto;
  document.querySelectorAll(".mit-detektor").forEach((e) => { e.hidden = !detektor; });
});
ladeBeispiele().then(async () => {
  const m = location.hash.match(/^#beispiel=(\d+)$/);   // z. B. für Screenshots: Beispiel N direkt erkennen
  if (m) {
    zeigeBeispiel(await (await fetch(`/api/beispiele/${m[1]}/info`)).json());
  }
});

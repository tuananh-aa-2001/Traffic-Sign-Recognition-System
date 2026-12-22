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
let soll = null;        // Label des Beispiels als Struktur {haupt, zusatz} für den Vergleich
let funde = [];         // vom Detektor gefundene Rahmen in Bildpixeln {x, y, w, h, score}
let detektor = false;   // meldet /api/info, ob der YOLO-Detektor geladen ist

const prozent = (p) => `${Math.round(p * 100)} %`;

// Statuszeile unter dem Foto: sagt, was als Nächstes zu tun ist
function status(text) { $("fund-info").textContent = text; }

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
      status(detektor ? "Schildmast mit der Maus umrahmen – oder „Schilder finden“."
                      : "Schildmast mit der Maus umrahmen: Hauptschild und alle Zusatzschilder.");
      buehne.classList.remove("leer");
      zeichneNeu();
      $("erkennen").disabled = false;
      $("finden").disabled = !detektor;
      fertig();
    };
    img.onerror = fehler;
    img.src = url;
  });
}

function zeichneNeu() {
  $("zuruecksetzen").disabled = !rahmen;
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
  } else {
    status("Rahmen gewählt – „Erkennen“ drücken.");
  }
  zeichneNeu();
});
$("zuruecksetzen").addEventListener("click", () => {
  rahmen = null;
  zeichneNeu();
  status("Rahmen gelöscht – neuen Schildmast umrahmen.");
});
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
  const nr = ladeNr;                     // gehört zu diesem Foto; ein danach geladenes verwirft das Ergebnis
  const knopf = $("finden");
  knopf.disabled = true;
  status("Suche Schildmasten …");
  try {
    const blob = await (await fetch(foto.src)).blob();              // ganzes Foto (Datei oder Beispiel)
    const form = new FormData();
    form.append("bild", blob, "foto.png");
    const res = await fetch("/api/finden", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const d = await res.json();
    if (nr !== ladeNr) return;                           // inzwischen ein anderes Foto geladen
    const sx = foto.naturalWidth / d.breite, sy = foto.naturalHeight / d.hoehe;   // falls der Server anders dekodiert
    funde = d.rahmen.map((b) => ({ x: b.x0 * sx, y: b.y0 * sy, w: (b.x1 - b.x0) * sx, h: (b.y1 - b.y0) * sy, score: b.score }));
    rahmen = null;
    zeichneNeu();
    status(funde.length
      ? `${funde.length} Schildmast${funde.length === 1 ? "" : "en"} gefunden – einen gelben Rahmen anklicken (oder selbst umrahmen).`
      : "Keine Schildmasten gefunden – bitte selbst umrahmen.");
  } catch (fehler) {
    status(`Fehler bei der Suche: ${fehler.message}`);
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
let erkennNr = 0;       // nur die Antwort der zuletzt gestarteten Erkennung wird angezeigt

async function erkennen() {
  const nr = ++erkennNr;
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
    const ergebnis = await res.json();
    if (nr !== erkennNr) return;                         // überholt: eine neuere Erkennung läuft oder ist fertig
    if (vorschauUrl) URL.revokeObjectURL(vorschauUrl);
    vorschauUrl = URL.createObjectURL(blob);
    $("vorschau").src = vorschauUrl;
    zeigeErgebnis(ergebnis);
  } catch (fehler) {
    if (nr !== erkennNr) return;
    $("fehler").textContent = `Fehler: ${fehler.message}`;
    $("fehler").hidden = false;
    $("leer").hidden = false;
    $("inhalt").hidden = true;
  } finally {
    if (nr === erkennNr) {
      knopf.disabled = false;
      $("laedt").hidden = true;
    }
  }
}
$("erkennen").addEventListener("click", erkennen);
$("gradcam").addEventListener("change", () => { if (foto && !$("inhalt").hidden) erkennen(); });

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
    $("warnung").replaceChildren(element("b", "", "Unsicher: "), document.createTextNode(e.gruende.join(" ") +
      (labelAktiv() ? "" : " Tipp: Rahmen eng um Hauptschild und alle Zusatzschilder ziehen.")));
  }

  // Antwort zuerst: für wen die Regel gilt
  const r = e.regel;
  const zeilen = [["gilt für", pillen(r.gilt_fuer, "gilt"), "gilt-zeile"]];
  if (r.ausgenommen.length) zeilen.push(["ausgenommen", pillen(r.ausgenommen, "ausgenommen")]);
  if (r.nicht_betroffen.length) zeilen.push(["nicht betroffen", pillen(r.nicht_betroffen, "nicht")]);
  r.bedingungen.forEach((b) => zeilen.push(["Bedingung", element("span", "", b)]));
  r.hinweise.forEach((h) => zeilen.push(["Hinweis", element("span", "", h)]));
  if (r.unklar.length) zeilen.push(["unklar", element("span", "", r.unklar.join(", "))]);
  $("regel").replaceChildren(...zeilen.flatMap(([k, inhalt, klasse]) => {
    if (klasse) inhalt.classList.add(klasse);
    return [element("span", "schluessel", k), inhalt];
  }));
  $("regeltext").textContent = r.text;

  // Was erkannt wurde
  $("hauptname").textContent = e.haupt[0].name;
  $("hauptp").textContent = prozent(e.haupt[0].p);
  const chips = e.zusatz.length
    ? e.zusatz.map((z) => {
      if (z.quelle === "ocr") {                         // aus dem gelesenen Text, keine Netz-Wahrscheinlichkeit
        const c = element("span", "chip gelesen", z.anzeige);
        c.title = z.name;
        c.append(element("span", "", "gelesen"));
        return c;
      }
      const c = element("span", "chip", z.name); c.append(element("span", "", prozent(z.p))); return c;
    })
    : [element("span", "chip keins", "kein Zusatzzeichen")];
  $("zusatz").replaceChildren(...chips);
  $("ocr").hidden = !e.ocr;
  if (e.ocr) {
    $("ocr").replaceChildren(element("b", "", "Gelesen:"),
      document.createTextNode(`„${e.ocr.text}“` + (e.ocr.korrigiert ? ` → korrigiert „${e.ocr.korrigiert}“` : "")
        + (e.ocr.klasse ? "" : " (nicht zugeordnet)")));
  }
  $("camblock").hidden = !e.gradcam;
  if (e.gradcam) $("cam").src = e.gradcam;

  // Vergleich mit dem Testlabel (nur beim vorgewählten Mast eines Beispiels)
  $("label").hidden = !labelAktiv();
  if (labelAktiv()) zeigeVergleich(e);

  $("haupt").replaceChildren(...e.haupt.map((h, i) => balken(h, i === 0)));
  $("vorhanden").textContent = `Zusatzschild ${e.zusatz_vorhanden >= 0.5 ? "erkannt" : "nicht erkannt"} (${prozent(e.zusatz_vorhanden)}); ein Zusatzzeichen zählt ab 50 %.`;
  $("knapp").textContent = e.zusatz_knapp.length
    ? "Knapp darunter: " + e.zusatz_knapp.map((z) => `${z.name} (${prozent(z.p)})`).join(", ")
    : "";
}

function zeigeVergleich(e) {
  const box = $("label");
  if (!soll) {                                           // altes Format: nur der Text
    box.className = "label";
    box.replaceChildren(element("span", "", "Testlabel: "), element("span", "soll", label));
    return;
  }
  const erkannt = e.zusatz.map((z) => z.name);
  const fehlt = soll.zusatz.filter((z) => !erkannt.includes(z));       // im Label, aber nicht erkannt
  const zuviel = erkannt.filter((z) => !soll.zusatz.includes(z));      // erkannt, aber nicht im Label
  const treffer = erkannt.filter((z) => soll.zusatz.includes(z));
  const hauptOk = e.haupt[0].name === soll.haupt;
  const zusatzOk = !fehlt.length && !zuviel.length;

  let zeichen, art, kopf;
  if (hauptOk && zusatzOk) {
    [zeichen, art, kopf] = ["✓", "stimmt", "Stimmt mit dem Testlabel überein"];
  } else if (hauptOk && treffer.length) {
    [zeichen, art, kopf] = ["◐", "teilweise", "Teilweise richtig"];
  } else {
    [zeichen, art, kopf] = ["✗", "abweichung", "Weicht vom Testlabel ab"];
  }
  const zeilen = [];
  if (!hauptOk) zeilen.push(`Hauptschild laut Label: ${soll.haupt}`);
  if (treffer.length && !zusatzOk) zeilen.push(`richtig erkannt: ${treffer.join(", ")}`);
  if (fehlt.length) zeilen.push(`übersehen: ${fehlt.join(", ")}`);
  if (zuviel.length) zeilen.push(`nicht im Label: ${zuviel.join(", ")}`);

  box.className = `label ${art}`;
  const text = element("div", "vergleich");
  text.append(element("b", "", kopf), ...zeilen.map((z) => element("div", "soll", z)));
  box.replaceChildren(element("span", "zeichen", zeichen), text);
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
  soll = null;
  markiereBeispiel(null);
  ladeFoto(url);
}

async function zeigeBeispiel(b, knopf = null) {
  const nr = ++beispielNr;
  markiereBeispiel(knopf, null);
  soll = b.soll || null;
  labelRahmen = null;
  await ladeFoto(b.foto || b.url);
  if (nr !== beispielNr) return;                       // inzwischen wurde ein anderes Beispiel geklickt
  markiereBeispiel(knopf, b.label);
  if (b.foto) {
    const [x0, y0, x1, y1] = b.rahmen;
    rahmen = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    labelRahmen = { ...rahmen };
    zeichneNeu();
    status("Geprüfter Schildmast des Beispiels ist vorgewählt – eigenen Rahmen ziehen oder ein anderes Beispiel wählen.");
  }
  erkennen();
}

fetch("/api/info").then((r) => r.json()).then((i) => {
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

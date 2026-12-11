// UI translations loaded from /static/translations/<lang>.json.
// English is the default and the fallback for missing keys.
// To add a language: create translations/<code>.json and list it in LANGUAGES.
// Usage: t("key", {v: value}) replaces {v} in the string.
"use strict";

const LANGUAGES = { en: "EN", ja: "日本語" };
const I18N = {}; // lang -> {key: string}, filled by loadLanguage()
let LANG = localStorage.getItem("streamvc-lang") || "en";

async function loadLanguage(lang) {
  if (!I18N[lang]) {
    const res = await fetch(`/static/translations/${lang}.json`);
    if (!res.ok) throw new Error(`translation "${lang}" not found`);
    I18N[lang] = await res.json();
  }
}

function t(key, vars = {}) {
  const s = I18N[LANG]?.[key] ?? I18N.en?.[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? ""));
}

/** Fill every element marked with data-i18n / data-i18n-placeholder / data-i18n-title. */
function applyI18n(root = document) {
  document.documentElement.lang = LANG;
  root.querySelectorAll("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
  root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => (el.placeholder = t(el.dataset.i18nPlaceholder)));
  root.querySelectorAll("[data-i18n-title]").forEach((el) => (el.title = t(el.dataset.i18nTitle)));
}

async function setLang(lang) {
  if (!(lang in LANGUAGES)) lang = "en";
  await loadLanguage("en"); // fallback
  await loadLanguage(lang);
  LANG = lang;
  localStorage.setItem("streamvc-lang", LANG);
  applyI18n();
}

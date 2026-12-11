//! macOS-like look: light grey sidebar, white rounded cards, system blue
//! accent, SF / Segoe UI fonts with a Japanese fallback.

use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Margin, Shadow, Stroke, Style,
    Visuals,
};

pub const ACCENT: Color32 = Color32::from_rgb(0, 122, 255);
pub const RED: Color32 = Color32::from_rgb(255, 59, 48);
pub const GREEN: Color32 = Color32::from_rgb(52, 199, 89);
pub const ORANGE: Color32 = Color32::from_rgb(255, 149, 0);
pub const WINDOW: Color32 = Color32::from_rgb(246, 246, 248);
pub const SIDEBAR: Color32 = Color32::from_rgb(234, 234, 238);
pub const CARD: Color32 = Color32::WHITE;
pub const TEXT: Color32 = Color32::from_rgb(29, 29, 31);
pub const SECONDARY: Color32 = Color32::from_rgb(110, 110, 115);
pub const SEPARATOR: Color32 = Color32::from_rgb(222, 222, 226);
pub const RADIUS: u8 = 10;

/// System fonts, first match wins (UI font, then CJK fallback).
const UI_FONTS: &[&str] = &[
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/SFNSText.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
];
const CJK_FONTS: &[&str] = &[
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
];

fn first_font(paths: &[&str]) -> Option<Vec<u8>> {
    paths.iter().find_map(|p| std::fs::read(p).ok())
}

pub fn install(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let mut front = Vec::new();
    if let Some(bytes) = first_font(UI_FONTS) {
        fonts
            .font_data
            .insert("system-ui".into(), FontData::from_owned(bytes).into());
        front.push("system-ui".to_owned());
    }
    if let Some(bytes) = first_font(CJK_FONTS) {
        fonts
            .font_data
            .insert("system-cjk".into(), FontData::from_owned(bytes).into());
    }
    if let Some(list) = fonts.families.get_mut(&FontFamily::Proportional) {
        for (i, name) in front.iter().enumerate() {
            list.insert(i, name.clone());
        }
        if fonts.font_data.contains_key("system-cjk") {
            list.push("system-cjk".to_owned());
        }
    }
    if fonts.font_data.contains_key("system-cjk") {
        if let Some(list) = fonts.families.get_mut(&FontFamily::Monospace) {
            list.push("system-cjk".to_owned());
        }
    }
    ctx.set_fonts(fonts);

    let mut visuals = Visuals::light();
    visuals.panel_fill = WINDOW;
    visuals.window_fill = CARD;
    visuals.extreme_bg_color = Color32::from_rgb(238, 238, 241);
    visuals.faint_bg_color = Color32::from_rgb(242, 242, 245);
    visuals.override_text_color = Some(TEXT);
    visuals.selection.bg_fill = ACCENT;
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.hyperlink_color = ACCENT;
    visuals.window_corner_radius = CornerRadius::same(RADIUS);
    visuals.menu_corner_radius = CornerRadius::same(8);
    visuals.window_shadow = Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: Color32::from_black_alpha(40),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 12,
        spread: 0,
        color: Color32::from_black_alpha(30),
    };
    visuals.window_stroke = Stroke::new(1.0, SEPARATOR);
    for w in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
        &mut visuals.widgets.open,
    ] {
        w.corner_radius = CornerRadius::same(6);
    }
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, SEPARATOR);
    visuals.widgets.inactive.weak_bg_fill = Color32::WHITE;
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(229, 229, 234);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(210, 210, 215));
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(248, 248, 250);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(190, 190, 196));
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(236, 236, 240);
    visuals.slider_trailing_fill = true;

    let mut style = Style {
        visuals,
        ..Style::default()
    };
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 5.0);
    style.spacing.interact_size.y = 26.0;
    style.spacing.window_margin = Margin::same(14);
    for (text_style, size) in [
        (egui::TextStyle::Heading, 22.0),
        (egui::TextStyle::Body, 14.0),
        (egui::TextStyle::Button, 14.0),
        (egui::TextStyle::Small, 11.5),
        (egui::TextStyle::Monospace, 13.0),
    ] {
        if let Some(font) = style.text_styles.get_mut(&text_style) {
            font.size = size;
        }
    }
    ctx.all_styles_mut(|s| *s = style.clone());
    ctx.set_theme(egui::Theme::Light);
}

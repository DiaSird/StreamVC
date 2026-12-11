//! Small macOS-style widgets: traffic lights, switch, segmented control,
//! cards, level meters.

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Response, Sense, Shadow, Stroke, Ui, vec2,
};

use crate::theme;

/// White rounded card with a soft shadow.
pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .fill(theme::CARD)
        .corner_radius(CornerRadius::same(theme::RADIUS))
        .stroke(Stroke::new(1.0, theme::SEPARATOR))
        .shadow(Shadow {
            offset: [0, 1],
            blur: 4,
            spread: 0,
            color: Color32::from_black_alpha(12),
        })
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// Small grey upper-case section title.
pub fn section(ui: &mut Ui, text: &str) {
    ui.label(
        egui::RichText::new(text.to_uppercase())
            .size(11.0)
            .color(theme::SECONDARY)
            .strong(),
    );
}

pub enum Light {
    Close,
    Minimize,
    Zoom,
}

/// One of the three window buttons; shows its glyph while the group is hovered.
pub fn traffic_light(ui: &mut Ui, kind: &Light, group_hovered: bool) -> Response {
    let (rect, response) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::click());
    let (fill, glyph) = match kind {
        Light::Close => (Color32::from_rgb(255, 95, 87), "×"),
        Light::Minimize => (Color32::from_rgb(254, 188, 46), "−"),
        Light::Zoom => (Color32::from_rgb(40, 200, 64), "+"),
    };
    let painter = ui.painter();
    painter.circle(
        rect.center(),
        6.0,
        fill,
        Stroke::new(0.5, fill.gamma_multiply(0.8)),
    );
    if group_hovered {
        painter.text(
            rect.center() - vec2(0.0, 0.5),
            Align2::CENTER_CENTER,
            glyph,
            FontId::proportional(10.0),
            Color32::from_black_alpha(150),
        );
    }
    response
}

/// iOS / macOS style on-off switch.
pub fn switch(ui: &mut Ui, on: &mut bool) -> Response {
    let size = vec2(34.0, 20.0);
    let (rect, mut response) = ui.allocate_exact_size(size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    let t = ui.ctx().animate_bool_responsive(response.id, *on);
    let off = Color32::from_rgb(216, 216, 220);
    let bg = Color32::from_rgb(
        lerp(off.r(), theme::GREEN.r(), t),
        lerp(off.g(), theme::GREEN.g(), t),
        lerp(off.b(), theme::GREEN.b(), t),
    );
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(10), bg);
    let x = egui::lerp((rect.left() + 10.0)..=(rect.right() - 10.0), t);
    painter.circle(
        egui::pos2(x, rect.center().y),
        8.0,
        Color32::WHITE,
        Stroke::new(0.5, Color32::from_black_alpha(30)),
    );
    response
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn lerp(a: u8, b: u8, t: f32) -> u8 {
    f32::mul_add((f32::from(b) - f32::from(a)), t, f32::from(a))
        .round()
        .clamp(0.0, 255.0) as u8
}

/// Segmented control; returns true when the selection changed.
pub fn segmented<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, options: &[(T, &str)]) -> bool {
    let mut changed = false;
    Frame::new()
        .fill(Color32::from_rgb(232, 232, 236))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.horizontal(|ui| {
                for (option, label) in options {
                    let selected = *value == *option;
                    let text = egui::RichText::new(*label).size(13.0);
                    let button = egui::Button::new(text)
                        .fill(if selected {
                            Color32::WHITE
                        } else {
                            Color32::TRANSPARENT
                        })
                        .stroke(if selected {
                            Stroke::new(0.5, theme::SEPARATOR)
                        } else {
                            Stroke::NONE
                        })
                        .corner_radius(CornerRadius::same(5))
                        .min_size(vec2(96.0, 24.0));
                    if ui.add(button).clicked() && !selected {
                        *value = *option;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// Horizontal level meter for a peak amplitude (-60 .. 0 dBFS).
pub fn meter(ui: &mut Ui, label: &str, peak: f32) {
    let db = if peak > 0.0 {
        20.0 * peak.log10()
    } else {
        f32::NEG_INFINITY
    };
    let frac = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    ui.horizontal(|ui| {
        ui.add_sized(
            vec2(64.0, 18.0),
            egui::Label::new(egui::RichText::new(label).color(theme::SECONDARY)),
        );
        let width = (ui.available_width() - 70.0).max(40.0);
        let (rect, _) = ui.allocate_exact_size(vec2(width, 8.0), Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(
            rect,
            CornerRadius::same(4),
            Color32::from_rgb(229, 229, 234),
        );
        let mut fill = rect;
        fill.set_width(rect.width() * frac);
        let color = if db > -3.0 {
            theme::RED
        } else if db > -12.0 {
            theme::ORANGE
        } else {
            theme::GREEN
        };
        painter.rect_filled(fill, CornerRadius::same(4), color);
        let text = if db.is_finite() {
            format!("{db:.0} dB")
        } else {
            "–".to_owned()
        };
        ui.label(
            egui::RichText::new(text)
                .monospace()
                .color(theme::SECONDARY),
        );
    });
}

/// "key  value" rows of a statistics grid.
pub fn stat_row(ui: &mut Ui, key: &str, value: impl Into<String>) {
    ui.label(egui::RichText::new(key).color(theme::SECONDARY));
    ui.label(egui::RichText::new(value.into()).monospace());
    ui.end_row();
}

/// Big pill-shaped primary button.
pub fn primary_button(ui: &mut Ui, text: &str, color: Color32, enabled: bool) -> Response {
    let button = egui::Button::new(
        egui::RichText::new(text)
            .color(Color32::WHITE)
            .size(15.0)
            .strong(),
    )
    .fill(if enabled {
        color
    } else {
        color.gamma_multiply(0.45)
    })
    .stroke(Stroke::NONE)
    .corner_radius(CornerRadius::same(18))
    .min_size(vec2(180.0, 36.0));
    ui.add_enabled(enabled, button)
}

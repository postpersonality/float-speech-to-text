//! Presses a key chord through zwp_virtual_keyboard_v1, e.g. `paste-keys ctrl shift v`.
//!
//! cosmic-comp 1.11 derives the client's modifier state from the virtual
//! keyboard's key presses and its keymap, not from the `modifiers` request, so
//! the keymap maps Control_L and Shift_L to their modifiers and the chord is
//! sent as real key presses (wtype's `-M` loses Ctrl and Shift there).
//!
//! shortcut: exists only for that cosmic-comp behaviour; once `wtype -M ctrl -M shift -k v`
//! pastes in a terminal again, go back to wtype in fstt.py and delete this tool.
use std::io::{Seek, Write};
use std::os::fd::AsFd;

use wayland_client::{
    Connection, Dispatch, QueueHandle,
    protocol::{wl_keyboard::KeymapFormat, wl_registry, wl_seat},
};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};

// Evdev codes of the physical keys, so apps matching shortcuts by keycode work too.
const KEYMAP: &str = "xkb_keymap {
xkb_keycodes \"paste-keys\" { minimum = 8; maximum = 255;
  <LCTL> = 37; <LFSH> = 50; <AB04> = 55; <INS> = 118; };
xkb_types \"paste-keys\" { include \"complete\" };
xkb_compatibility \"paste-keys\" { include \"complete\" };
xkb_symbols \"paste-keys\" {
  key <LCTL> { [ Control_L ] };
  key <LFSH> { [ Shift_L ] };
  key <AB04> { [ v, V ] };
  key <INS> { [ Insert ] };
  modifier_map Control { <LCTL> };
  modifier_map Shift { <LFSH> };
};
};
";

/// (name, evdev code, modifier mask it holds)
const KEYS: [(&str, u32, u32); 4] = [("ctrl", 29, 4), ("shift", 42, 1), ("v", 47, 0), ("insert", 110, 0)];

#[derive(Default)]
struct App {
    manager: Option<ZwpVirtualKeyboardManagerV1>,
    seat: Option<wl_seat::WlSeat>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for App {
    fn event(app: &mut Self, registry: &wl_registry::WlRegistry, event: wl_registry::Event, _: &(), _: &Connection, qh: &QueueHandle<Self>) {
        if let wl_registry::Event::Global { name, interface, .. } = event {
            match interface.as_str() {
                "zwp_virtual_keyboard_manager_v1" => app.manager = Some(registry.bind(name, 1, qh, ())),
                "wl_seat" if app.seat.is_none() => app.seat = Some(registry.bind(name, 1, qh, ())),
                _ => {}
            }
        }
    }
}

wayland_client::delegate_noop!(App: ignore wl_seat::WlSeat);
wayland_client::delegate_noop!(App: ignore ZwpVirtualKeyboardManagerV1);
wayland_client::delegate_noop!(App: ignore ZwpVirtualKeyboardV1);

fn main() {
    let names: Vec<String> = std::env::args().skip(1).map(|arg| arg.to_lowercase()).collect();
    let chord: Vec<(u32, u32)> = names
        .iter()
        .map(|name| match KEYS.iter().find(|(key, _, _)| key == name) {
            Some((_, code, mask)) => (*code, *mask),
            None => {
                eprintln!("paste-keys: unknown key '{name}', known: ctrl shift v insert");
                std::process::exit(2);
            }
        })
        .collect();
    if chord.is_empty() {
        eprintln!("usage: paste-keys <key>... (e.g. paste-keys ctrl shift v)");
        std::process::exit(2);
    }

    let conn = Connection::connect_to_env().unwrap_or_else(|error| fail(&format!("wayland: {error}")));
    let mut queue = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut app = App::default();
    queue.roundtrip(&mut app).unwrap_or_else(|error| fail(&error.to_string()));
    let (Some(manager), Some(seat)) = (app.manager.take(), app.seat.take()) else {
        fail("compositor has no zwp_virtual_keyboard_manager_v1 or wl_seat");
    };
    let keyboard = manager.create_virtual_keyboard(&seat, &qh, ());

    let mut keymap = tempfile();
    keymap.write_all(KEYMAP.as_bytes()).and_then(|_| keymap.write_all(&[0])).unwrap_or_else(|error| fail(&error.to_string()));
    keymap.rewind().unwrap_or_else(|error| fail(&error.to_string()));
    keyboard.keymap(KeymapFormat::XkbV1.into(), keymap.as_fd(), KEYMAP.len() as u32 + 1);
    queue.roundtrip(&mut app).unwrap_or_else(|error| fail(&error.to_string()));

    // The modifiers request is still sent for compositors that honour it.
    let mut mods = 0;
    let mut time = 0;
    let mut send = |code: u32, pressed: bool, mods: u32, app: &mut App| {
        time += 1;
        keyboard.key(time, code, pressed as u32);
        keyboard.modifiers(mods, 0, 0, 0);
        queue.roundtrip(app).unwrap_or_else(|error| fail(&error.to_string()));
    };
    for &(code, mask) in &chord {
        mods |= mask;
        send(code, true, mods, &mut app);
    }
    for &(code, mask) in chord.iter().rev() {
        mods &= !mask;
        send(code, false, mods, &mut app);
    }
    keyboard.destroy();
    let _ = conn.flush();
}

fn tempfile() -> std::fs::File {
    let path = std::env::temp_dir().join(format!("paste-keys-{}", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap_or_else(|error| fail(&format!("{}: {error}", path.display())));
    let _ = std::fs::remove_file(&path);
    file
}

fn fail(message: &str) -> ! {
    eprintln!("paste-keys: {message}");
    std::process::exit(1);
}

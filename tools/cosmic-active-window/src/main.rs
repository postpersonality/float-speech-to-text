use cosmic_protocols::toplevel_info::v1::client::{
    zcosmic_toplevel_handle_v1, zcosmic_toplevel_info_v1,
};
use wayland_client::{protocol::wl_registry, Connection, Dispatch, QueueHandle};

#[derive(Default)]
struct AppData {
    toplevel_info: Option<zcosmic_toplevel_info_v1::ZcosmicToplevelInfoV1>,
    toplevels: Vec<Toplevel>,
}

#[derive(Clone)]
struct Toplevel {
    handle: zcosmic_toplevel_handle_v1::ZcosmicToplevelHandleV1,
    app_id: Option<String>,
    state: Vec<State>,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Maximized = 0,
    Minimized = 1,
    Activated = 2,
    Fullscreen = 3,
    Sticky = 4,
}

impl TryFrom<u32> for State {
    type Error = ();

    fn try_from(val: u32) -> Result<Self, Self::Error> {
        match val {
            0 => Ok(State::Maximized),
            1 => Ok(State::Minimized),
            2 => Ok(State::Activated),
            3 => Ok(State::Fullscreen),
            4 => Ok(State::Sticky),
            _ => Err(()),
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for AppData {
    fn event(
        app_data: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<AppData>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version: _,
        } = event
        {
            if interface == "zcosmic_toplevel_info_v1" {
                app_data.toplevel_info = Some(
                    registry.bind::<zcosmic_toplevel_info_v1::ZcosmicToplevelInfoV1, _, _>(
                        name,
                        1,
                        qh,
                        (),
                    ),
                );
            }
        }
    }
}

impl Dispatch<zcosmic_toplevel_info_v1::ZcosmicToplevelInfoV1, ()> for AppData {
    fn event(
        app_data: &mut Self,
        _: &zcosmic_toplevel_info_v1::ZcosmicToplevelInfoV1,
        event: zcosmic_toplevel_info_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<AppData>,
    ) {
        if let zcosmic_toplevel_info_v1::Event::Toplevel { toplevel } = event {
            app_data.toplevels.push(Toplevel {
                handle: toplevel,
                app_id: None,
                state: Vec::new(),
            });
        }
    }

    wayland_client::event_created_child!(
        AppData,
        zcosmic_toplevel_info_v1::ZcosmicToplevelInfoV1,
        [
            zcosmic_toplevel_info_v1::EVT_TOPLEVEL_OPCODE => (
                zcosmic_toplevel_handle_v1::ZcosmicToplevelHandleV1,
                ()
            ),
        ]
    );
}

impl Dispatch<zcosmic_toplevel_handle_v1::ZcosmicToplevelHandleV1, ()> for AppData {
    fn event(
        app_data: &mut Self,
        toplevel: &zcosmic_toplevel_handle_v1::ZcosmicToplevelHandleV1,
        event: zcosmic_toplevel_handle_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<AppData>,
    ) {
        match event {
            zcosmic_toplevel_handle_v1::Event::AppId { app_id } => {
                if let Some(info) = app_data
                    .toplevels
                    .iter_mut()
                    .find(|t| &t.handle == toplevel)
                {
                    info.app_id = Some(app_id);
                }
            }
            zcosmic_toplevel_handle_v1::Event::State { state } => {
                if let Some(info) = app_data
                    .toplevels
                    .iter_mut()
                    .find(|t| &t.handle == toplevel)
                {
                    info.state = state
                        .chunks_exact(4)
                        .filter_map(|chunk| {
                            State::try_from(u32::from_ne_bytes(chunk.try_into().ok()?)).ok()
                        })
                        .collect();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let conn = match Connection::connect_to_env() {
        Ok(conn) => conn,
        Err(_) => {
            std::process::exit(1);
        }
    };
    let display = conn.display();
    let mut event_queue = conn.new_event_queue();
    let qh = event_queue.handle();
    let _registry = display.get_registry(&qh, ());

    let mut app_data = AppData::default();
    if event_queue.roundtrip(&mut app_data).is_err() {
        std::process::exit(1);
    }
    if event_queue.roundtrip(&mut app_data).is_err() {
        std::process::exit(1);
    }

    if app_data.toplevel_info.is_none() {
        std::process::exit(1);
    }

    let active_app_id = app_data
        .toplevels
        .iter()
        // COSMIC keeps the Xwayland Video Bridge window Activated next to the
        // really focused window, and the bridge never takes input.
        .find(|toplevel| {
            toplevel.state.contains(&State::Activated)
                && toplevel.app_id.as_deref() != Some("xwaylandvideobridge")
        })
        .and_then(|toplevel| toplevel.app_id.clone());

    if let Some(app_id) = active_app_id {
        print!("{}", app_id);
        std::process::exit(0);
    }

    std::process::exit(1);
}

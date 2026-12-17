//! The default bearer's TUN interface: created when NAS activates the default
//! EPS bearer with an IPv4 PDN address (TS 24.301 §6.4.1.3), and bridged to
//! the user plane both ways.
//!
//! With `tun.configure_routing` (the default, as the NR UE's), the interface
//! also gets the NR UE's policy routing for a PDU session (#653,
//! `nextgsim_ue::tun::routing`): a default route through it in a table of its
//! own and a rule `from <PDN address> lookup <that table>`. Packets from the
//! PDN address leave through the bearer, and the kernel's reverse-path filter
//! (`net.ipv4.conf.*.rp_filter`) accepts the bearer's downlink from any source.
//! Without it, a UE in a namespace with no default route through the TUN lost
//! every downlink packet from outside its own subnets wherever the filter was
//! on, as the NR UE did before #650. The rule follows a new PDN address, and
//! goes when the UE detaches or stops. Before, the setting was read by nothing.

use std::net::Ipv4Addr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nextgsim_eps_nas::ie::PdnAddress;
use nextgsim_eps_nas::EmmState;
use nextgsim_ue::tun::{
    program_session_route, remove_session_route, SessionRoute, TunConfig, TunInterface,
};
use tokio::sync::{mpsc, watch};

use crate::config::TunSettings;
use crate::nas::EpsNasStatus;

/// How often the bridge looks at the NAS status for a new bearer, a new PDN
/// address or a detach.
const STATUS_POLL: Duration = Duration::from_millis(200);

/// The IPv4 PDN address of the default bearer NAS holds now, with its EBI.
pub fn bearer_ipv4(status: &Mutex<EpsNasStatus>) -> Option<(u8, Ipv4Addr)> {
    let b = status.lock().ok()?.bearer.clone()?;
    match b.pdn_address {
        PdnAddress::Ipv4(a) | PdnAddress::Ipv4v6(_, a) => Some((b.ebi, a)),
        other => {
            log::warn!("default bearer PDN address {other:?}: no IPv4 for the TUN interface");
            None
        }
    }
}

/// Bridge the default bearer to a TUN interface: wait for NAS to activate
/// the default EPS bearer with an IPv4 PDN address, give the interface that
/// address (and, with `configure_routing`, its route and rule), and pump
/// packets both ways until the UE detaches or `stop` turns true.
///
/// The interface outlives the bearer. When a later attach (after a SERVICE
/// REJECT, or a network-initiated detach) activates a default bearer with a
/// different PDN address, the same interface takes the new address, so its
/// name -- and whatever the host routes through it -- stays; the rule moves to
/// the new address.
///
/// Returns once the rule is removed, so a caller that awaits it on stop
/// leaves no rule behind (the route goes with the interface).
pub async fn tun_bridge(
    settings: TunSettings,
    status: Arc<Mutex<EpsNasStatus>>,
    ul_tx: mpsc::Sender<Vec<u8>>,
    mut dl_rx: mpsc::Receiver<Vec<u8>>,
    mut stop: watch::Receiver<bool>,
) {
    let mut poll = tokio::time::interval(STATUS_POLL);
    let (ebi, address) = loop {
        if *stop.borrow() {
            return;
        }
        if let Some(b) = bearer_ipv4(&status) {
            break b;
        }
        tokio::select! {
            _ = poll.tick() => {}
            // A dropped sender is a stop too: nothing can stop the bridge later.
            changed = stop.changed() => if changed.is_err() { return },
        }
    };
    let netmask = Ipv4Addr::new(255, 255, 255, 255);
    let config = TunConfig {
        name: Some(settings.name.unwrap_or_else(|| format!("lteuetun{ebi}"))),
        address: Some(address),
        netmask: Some(netmask),
        configure_routing: settings.configure_routing,
        psi: Some(ebi),
        ..TunConfig::default()
    };
    let tun = match TunInterface::create_and_configure(&config, i32::from(ebi)).await {
        Ok(t) => Arc::new(t),
        Err(e) => {
            log::error!("cannot create the TUN interface (CAP_NET_ADMIN needed): {e}");
            return;
        }
    };
    log::info!("default bearer EBI {ebi}: TUN interface up with {address}");
    let mut route = if settings.configure_routing {
        program_session_route(&tun, &format!("EBI {ebi}"), address).await
    } else {
        None
    };
    let reader = tun.clone();
    tokio::spawn(async move {
        while let Ok(p) = reader.recv().await {
            if ul_tx.send(p).await.is_err() {
                return;
            }
        }
    });
    let mut current = address;
    loop {
        tokio::select! {
            p = dl_rx.recv() => {
                let Some(p) = p else { break };
                if let Err(e) = tun.send(&p).await {
                    log::warn!("TUN write failed: {e}");
                }
            }
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    break;
                }
            }
            _ = poll.tick() => {
                // A detached UE has no PDN connection: its TUN goes down (#365).
                let detached = status
                    .lock()
                    .is_ok_and(|s| s.state == EmmState::Detached);
                if detached {
                    forget_route(&mut route, ebi).await;
                    match tun.set_up(false) {
                        Ok(()) => log::info!("detached: TUN interface {} down", tun.name()),
                        Err(e) => log::error!("cannot bring the TUN interface down: {e}"),
                    }
                    return;
                }
                let Some((ebi, a)) = bearer_ipv4(&status) else { continue };
                if a == current {
                    continue;
                }
                match tun.set_ipv4_address(a, netmask) {
                    Ok(()) => {
                        log::info!(
                            "default bearer EBI {ebi} re-established: TUN interface {} now {a} (was {current})",
                            tun.name()
                        );
                        current = a;
                        // The rule names the old address: it moves to the new one.
                        if settings.configure_routing {
                            forget_route(&mut route, ebi).await;
                            route = program_session_route(&tun, &format!("EBI {ebi}"), a).await;
                        }
                    }
                    Err(e) => log::error!("cannot re-address the TUN interface: {e}"),
                }
            }
        }
    }
    forget_route(&mut route, ebi).await;
}

/// Removes the rule and route programmed for the bearer, if any.
async fn forget_route(route: &mut Option<SessionRoute>, ebi: u8) {
    if let Some(r) = route.take() {
        remove_session_route(r, &format!("EBI {ebi}")).await;
    }
}

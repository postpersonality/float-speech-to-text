# Trackpad scroll on Bazzite (ThinkPad T14s, Elan touchpad)

## What is actually wrong

The touchpad is not dead and no account setting is involved. On a cold boot
`psmouse` probes the touchpad before the SMBus adapter exists, gives up, and
leaves the pad in relative-mouse mode:

    psmouse serio1: elantech: Trying to set up SMBus access
    psmouse serio1: elantech: SMbus companion is not ready yet
    psmouse serio1: elantech: ps2 command 0x00 failed
    psmouse serio1: elantech: failed to initialise registers
    psmouse serio1: elantech: failed to put touchpad into absolute mode

Result: the pad shows up as "PS/2 Logitech Wheel Mouse" with capabilities
"pointer" only. A device with only `pointer` cannot produce two-finger scroll,
so nothing in gsettings, dconf or the shell extensions can bring it back.

This is why scroll works for a while after suspend/resume: the resume re-probes
the pad when the SMBus adapter is already up. Accounts are irrelevant, which is
why a fresh user looked like it "fixed" it - the working state came from timing,
not from the account.

## Fix it permanently

Kernel argument, one reboot:

    sudo rpm-ostree kargs --append-if-missing=psmouse.elantech_smbus=0
    sudo systemctl reboot

After the reboot check:

    sudo dmesg | grep -i elantech
    sudo libinput list-devices | grep -A1 -iE 'touchpad|elan'

Good: a device named something with "Touchpad", `Capabilities: pointer gesture`,
and no "failed to put touchpad into absolute mode".
Bad, still "PS/2 Logitech Wheel Mouse" with `pointer` only - undo and use the
service below:

    sudo rpm-ostree kargs --delete-if-present=psmouse.elantech_smbus
    sudo systemctl reboot

## Fallback: re-probe at every boot

Does at boot what suspend/resume does. `/etc` is a normal directory on Bazzite,
so this survives image updates.

    sudo tee /etc/systemd/system/touchpad-reprobe.service >/dev/null <<'UNIT'
    [Unit]
    Description=Re-probe Elan touchpad after SMBus is ready
    After=multi-user.target

    [Service]
    Type=oneshot
    ExecStart=/bin/sh -c 'echo -n serio1 > /sys/bus/serio/drivers/psmouse/unbind; sleep 1; echo -n serio1 > /sys/bus/serio/drivers/psmouse/bind'

    [Install]
    WantedBy=multi-user.target
    UNIT

    sudo systemctl daemon-reload
    sudo systemctl enable --now touchpad-reprobe.service
    sudo dmesg | grep -i elantech | tail -6

## Emergency: fix without a reboot

Same effect as resume, works until the next reboot:

    sudo sh -c 'echo -n serio1 > /sys/bus/serio/drivers/psmouse/unbind'
    sudo sh -c 'echo -n serio1 > /sys/bus/serio/drivers/psmouse/bind'
    sleep 2
    sudo dmesg | grep -i elantech | tail -6

#!/bin/bash
# Reopen the Claude Code session of the Arc Pro B70 work after the card is installed.
# Usage: resume-session.sh [--check] [first message]
#   --check  print the state of the machine and do not open the session
# The state of the machine goes into the first message, so the session starts with facts about the new card.
# A check that fails never stops the script: opening the session comes first.

SESSION=ff35315d-04d6-4243-84a9-6e6775fcb676
REPO=/projects/llama.cpp
NOTES=profiling/intel/HANDOFF.md
VM=gtx970-vm

# PCI addresses of the devices with this vendor:device id
pci_find() {
    local dev
    for dev in /sys/bus/pci/devices/*; do
        [[ $(<"$dev/vendor"):$(<"$dev/device") == "$1" ]] && basename "$dev"
    done
}

# PCI addresses of the Intel display devices, without the integrated GPU
arc_cards() {
    local dev
    for dev in /sys/bus/pci/devices/*; do
        [[ $(<"$dev/vendor") == 0x8086 && $(<"$dev/class") == 0x03* && ${dev##*/} != 0000:00:02.0 ]] && basename "$dev"
    done
}

# An Arc card has a PCIe switch of its own and reports a false link of x1: the real link is the one of the root port
real_link() {
    local path root
    path=$(readlink -f "/sys/bus/pci/devices/$1")
    root=$(cut -d/ -f1-5 <<< "$path")
    echo "x$(<"$root/current_link_width"), $(<"$root/current_link_speed") now (slower when idle), $(<"$root/max_link_speed") at most"
}

largest_bar_gib() {
    local start end rest max=0
    while read -r start end rest; do
        ((end - start + 1 > max)) && max=$((end - start + 1))
    done < <(head -n 6 "/sys/bus/pci/devices/$1/resource")
    echo $((max >> 30))
}

report_arc() {
    local card id node cards
    cards=$(arc_cards)
    if [[ -z $cards ]]; then
        echo "Arc card: NOT FOUND on the PCI bus (power cable, slot, BIOS)"
        return
    fi
    for card in $cards; do
        id=$(<"/sys/bus/pci/devices/$card/device")
        echo "Arc card: $card, id $id (the B70 is 0xe223), driver $(basename "$(readlink -f "/sys/bus/pci/devices/$card/driver")")"
        echo "  link $(real_link "$card"), largest BAR $(largest_bar_gib "$card") GiB (32 with Resizable BAR on)"
        node=/dev/dri/by-path/pci-$card-render
        if [[ -w $node ]]; then
            echo "  render node $(readlink -f "$node"), writable"
        else
            echo "  render node $node: missing or not writable for $USER"
        fi
    done
    journalctl -k -b --no-pager -o cat 2> /dev/null | grep -E "^xe .*(GuC firmware|HuC firmware|recommended|wedged|\*ERROR\*)" | sort -u | head -n 8 | sed 's/^/  kernel: /'
}

report_rtx() {
    local card slot=/sys/bus/pci/devices/0000:00:01.0
    card=$(pci_find 0x10de:0x2786)
    if [[ -z $card ]]; then
        echo "RTX 4070: NOT FOUND on the PCI bus. Link of CPU slot 1: x$(<"$slot/current_link_width") (x0 = no card answers there)"
    else
        echo "RTX 4070: $card, link $(real_link "$card"), driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1 | head -n 1)"
    fi
}

report_vm() {
    local card configured
    card=$(pci_find 0x10de:0x13c2)
    configured=$(virsh -c qemu:///system dumpxml "$VM" 2> /dev/null |
        sed -nE "s/.*<address domain='0x([0-9a-f]+)' bus='0x([0-9a-f]+)' slot='0x([0-9a-f]+)' function='0x0'\/>.*/\1:\2:\3.0/p" | head -n 1)
    [[ -z $configured ]] && return
    if [[ $card == "$configured" ]]; then
        echo "GTX 970: $card, as in the config of $VM"
    else
        echo "GTX 970: now at ${card:-(not found)}, but $VM still passes $configured: fix it with 'virsh edit $VM' BEFORE starting the VM"
    fi
}

report() {
    echo "kernel $(uname -r), up since $(uptime -s)"
    report_arc
    report_rtx
    echo "qwen4-local.service: $(systemctl --user is-active qwen4-local.service)"
    report_vm
    echo "network: $(ip route show default | head -n 1 | cut -d' ' -f3-5)"
}

if [[ $1 == --check ]]; then
    report
    exit
fi

if pgrep -f "claude .*--resume $SESSION" > /dev/null; then
    echo "This session is already open in another terminal. Close it first (/exit)." >&2
    exit 1
fi

state=$(report)
echo "$state"
message=${*:-"The machine was turned off to install the Intel Arc Pro B70 and is on again. Read $NOTES and continue from there."}

cd "$REPO" || exit 1
PATH=$HOME/.local/bin:$PATH
exec claude --resume "$SESSION" --permission-mode acceptEdits --effort max "$message

State of the machine, from profiling/intel/resume-session.sh:
$state"

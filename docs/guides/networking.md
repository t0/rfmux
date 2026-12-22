# Network Configuration Guide

This guide covers network tuning and troubleshooting for optimal rfmux performance.

## UDP Buffer Sizes

For reliable long-duration data captures, increase your system's UDP receive buffer size.

The PFB (fast) stream is about 78 MB/s at its four-channel limit. On Linux
the pulse-capture source asks for a buffer as large as `rmem_max` allows, so
that limit sets how long a stall a capture can ride out. 256 MB
(268435456 bytes) holds about three seconds. On Windows and macOS use the
values below.

### Linux

**Temporary (until reboot):**
```bash
sudo sysctl net.core.rmem_max=268435456
```

**Permanent configuration:**

Add to `/etc/sysctl.conf` or create a file in `/etc/sysctl.d/` (e.g., `/etc/sysctl.d/99-rfmux.conf`):

```bash
net.core.rmem_max=268435456
```

Then reload:
```bash
sudo sysctl -p
```

### Windows

Increase buffer parameters via registry:

1. Press `Win+R`, type `regedit`, hit Enter
2. Navigate to: `HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Services\Afd\Parameters`
3. Create or modify DWORD (32-bit) values:
   - `DefaultReceiveWindow` = 67108864 (decimal)
   - `MaximumBufferSize` = 67108864 (decimal)
   - `MaximumDynamicBufferSize` = 67108864 (decimal)
4. Reboot for changes to take effect

### macOS

```bash
sudo sysctl -w kern.ipc.maxsockbuf=67108864
sudo sysctl -w net.inet.udp.recvspace=67108864
```

## Multicast Configuration

rfmux uses Source-Specific Multicast (SSM) for data streaming:

- **Multicast group:** 239.192.0.2
- **Data port:** 9876 (downsampled readout data)
- **PFB port:** 9877 (polyphase filterbank data)
- **Filtering:** By CRS serial number

SSM allows multiple CRS boards on the same network without interference.

On Linux, a receiver gets a stream only on the interface it joins on: the one
the route to the board's hostname uses or, for `parser`, the one given with
`-i` or `--interface-ip`. On a host whose stream arrives on another interface
than that route's (a separate data network), give `parser` the interface the
stream arrives on.

The 100 GbE CIC1 stream (`set_cic1_streamer` on the board) is readout data at
decimation stage 0, from the board's 100 GbE address on its own group and
port: group 239.192.0.4, port 9878. Its frames are 8282 bytes, so the 100 GbE
interface and switch need jumbo frames (an MTU of at least 8268). Receive it
on that interface: `parser -i IFACE --cic1`.

## MTU (Maximum Transmission Unit)

**Important:** Mismatched MTU settings can cause packet loss or connectivity issues.

### Linux

Check your interface MTU:
```bash
ip link show eth0
```

Set jumbo frames (if your network supports it):
```bash
sudo ip link set eth0 mtu 9000
```

### Windows

**Warning:** Windows does not accept MTU hints from DHCP, and this limitation extends to Hyper-V guests.

To check/set MTU:
```powershell
netsh interface ipv4 show interfaces
netsh interface ipv4 set subinterface "Ethernet" mtu=9000 store=persistent
```

If you're experiencing packet resolution issues on a jumbo-frame network, verify your host MTU matches the network configuration.

## Ethernet Interrupt Coalescing

For high-decimation captures (stage 6+), tune Ethernet interrupt coalescing to reduce low-volume packet loss:

**Temporary:**
```bash
sudo ethtool -C eth0 rx-usecs 150000
```

**Permanent (systemd):**

Create `/etc/systemd/network/10-eth0.link`:

```ini
[Match]
MACAddress=aa:bb:cc:dd:ee:ff  # Replace with your interface's MAC address

[Link]
Name=eth0
ReceiveQueues=4096      # Default may be smaller (check: ethtool -g eth0)
RxCoalesceSec=150ms     # Default may be smaller (check: ethtool -c eth0)
```

Restart networking or reboot to apply.

## Monitoring Packet Loss

Use the `parser` tool to monitor dropped packets:

```bash
parser --drop-stats
```

This reports statistics on:
- Total packets received
- Packets dropped by kernel
- Sequence number gaps
- Buffer overruns

High drop rates indicate:
1. Insufficient UDP buffer size
2. MTU mismatch
3. Network congestion
4. Slow packet processing (check CPU usage)

## Firewall Configuration

Ensure your firewall allows:
- **UDP multicast** on group 239.192.0.2 (and 239.192.0.4 for the CIC1 stream)
- **Ports 9876 and 9877** for incoming data (and 9878 for the CIC1 stream)
- **IGMP** for multicast group management

### Linux (ufw)

```bash
sudo ufw allow 9876/udp
sudo ufw allow 9877/udp
```

### Linux (iptables)

```bash
sudo iptables -A INPUT -p udp --dport 9876 -j ACCEPT
sudo iptables -A INPUT -p udp --dport 9877 -j ACCEPT
sudo iptables -A INPUT -p igmp -j ACCEPT
```

### Windows

Windows may prompt for firewall permission when running `py_get_samples` for the first time. Grant access to Python.

## CRS Board Discovery

CRS boards answer to `rfmux<serial>.local` over mDNS/Bonjour, and advertise
themselves as `_crs-rfmux._tcp`. Periscope's startup dialog and the record
dialog list the boards they find; from Python:

```python
rfmux.HardwareMap.discover().query(rfmux.CRS).all()   # [CRS(0033), ...]
```

From a shell:

```bash
# Ping a CRS board
ping rfmux0033.local

# List the boards on the network (Linux)
avahi-browse -rt _crs-rfmux._tcp

# List the boards on the network (macOS)
dns-sd -B _crs-rfmux._tcp
```

Discovery needs UDP port 5353 open to multicast (224.0.0.251), on the same
network segment as the board. If mDNS doesn't work, specify the IP address
directly in your hardware map YAML:

```yaml
!HardwareMap
- !CRS
  serial: "0033"
  hostname: "192.168.1.100"  # Use IP instead of rfmux0033.local
```

## Troubleshooting

### No packets received

1. Check firewall rules
2. Verify multicast routing: `ip route` should show multicast routes
3. Check interface is multicast-capable: `ip link show`
4. Verify CRS is streaming: check board status LEDs
5. On a host with several interfaces, check the receiver joins on the one the
   stream arrives on (see [Multicast Configuration](#multicast-configuration))

### Intermittent packet loss

1. Increase UDP buffer size
2. Check interrupt coalescing settings
3. Monitor CPU usage during capture
4. Verify MTU matches network configuration

### High latency

1. Check network switch configuration
2. Disable flow control if not needed
3. Check for network congestion (use `iperf3` to test bandwidth)
4. Verify no VLANs causing routing delays

## Performance Tuning Summary

For optimal performance:

```bash
# Increase UDP buffers
sudo sysctl -w net.core.rmem_max=268435456

# Set jumbo frames (if supported)
sudo ip link set eth0 mtu 9000

# Tune interrupt coalescing
sudo ethtool -C eth0 rx-usecs 150000

# Monitor for drops
parser --drop-stats
```

Adjust values based on your specific data rates and network environment.

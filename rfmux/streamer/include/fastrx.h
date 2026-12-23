#pragma once

/* fastrxd <-> client IPC: the shared control region, its rings, and the
 * descriptor handed to a client for one validated packet.
 *
 * FASTRXD_ABI_VERSION is set by cmake to a hash of this header, so the two
 * processes sharing the region below refuse to talk across a layout change. */
#ifndef FASTRXD_ABI_VERSION
# error "FASTRXD_ABI_VERSION undefined"
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <linux/if_ether.h>
#include <linux/ip.h>
#include <linux/udp.h>

#include "packet.h"

#define FASTRXD_SOCKET_DIR "/run/fastrxd"

/* Bitmasks, so must be < 32 */
#define FASTRXD_MAX_CLIENTS 8

/* The UMEM pool: DMA-able frames, and the whole latency budget.  Deep queues
 * (FILL, RX) are sized to this so that no frame is ever held back from the
 * NIC. */
#define FASTRXD_NUM_FRAMES 65536
#define FASTRXD_FRAME_SIZE 4096
#define FASTRXD_MAX_PKT_FRAGS 2
#define FASTRXD_UMEM_SIZE  ((uint64_t)FASTRXD_NUM_FRAMES * FASTRXD_FRAME_SIZE)

struct fastrxd_desc {
	/* The packet as the NIC delivered it: fragment i is frag_len[i] bytes at
	 * UMEM offset frag_off[i], fragment 0 starting with the Ethernet header.
	 * Where a packet splits is the NIC's business (its buffer size), so
	 * nothing here assumes a layout. */
	uint64_t frag_off[FASTRXD_MAX_PKT_FRAGS];
	uint32_t frag_len[FASTRXD_MAX_PKT_FRAGS];
	uint8_t  n_frags;

	/* The wire header exactly as received, validated by fastrxd (magic,
	 * version, samples_per_packet bounds, and that the payload is really
	 * present) before this descriptor was published. */
	struct fastrx_packet_header hdr;
};

/* Ethernet, IPv4 (no options) and UDP headers, ahead of the stream's own:
 * XDP hands them over verbatim, and checking them is the XDP filter's job */
inline constexpr size_t kNetHdrLen = sizeof(struct ethhdr)
		+ sizeof(struct iphdr)
		+ sizeof(struct udphdr);

/* The UMEM frame a fragment lies in: what a client releases, once each. */
static inline uint64_t fastrxd_frame_of(uint64_t frag_off) {
	return frag_off & ~(uint64_t)(FASTRXD_FRAME_SIZE - 1);
}

/* Single-producer/single-consumer rings shared across the process boundary.
 *
 * head and tail are free-running counters; the ring is empty when they are
 * equal.  Producer writes head; consumer writes tail; a misbehaving client can
 * corrupt its own ring but not fastrxd's state.
 *
 * Both rings have one entry per UMEM frame, so neither can ever fill: every
 * entry pins at least one distinct frame, and whoever is pushing holds a frame
 * that is not yet in the ring.  Producers therefore never read the consumer's
 * tail, and there is no full case to handle.  For the descriptor ring this
 * also sets how long a client may stall before anything is lost: the whole
 * pool, about 13 ms at 5 Mpps -- and when it does stall longer, it starves
 * the NIC for everyone.  Clients are cooperative, so that is accepted. */

#define FASTRXD_CACHELINE 64

/* Spin-wait hint: this thread is polling. */
static inline void cpu_relax() {
#if defined(__x86_64__)
	__builtin_ia32_pause();
#elif defined(__aarch64__)
	__asm__ __volatile__("yield");
#else
# error "cpu_relax: unsupported architecture"
#endif
}

struct fastrxd_desc_ring {
	alignas(FASTRXD_CACHELINE) std::atomic<uint32_t> head;  /* written by fastrxd */
	alignas(FASTRXD_CACHELINE) std::atomic<uint32_t> tail;  /* written by the client */
	alignas(FASTRXD_CACHELINE) struct fastrxd_desc entries[FASTRXD_NUM_FRAMES];
};

struct fastrxd_return_ring {
	alignas(FASTRXD_CACHELINE) std::atomic<uint32_t> head;  /* written by the client */
	alignas(FASTRXD_CACHELINE) std::atomic<uint32_t> tail;  /* written by fastrxd */
	alignas(FASTRXD_CACHELINE) uint64_t entries[FASTRXD_NUM_FRAMES];
};

/* Per-client slot in the control region. */
struct fastrxd_client_slot {
	/* Nonzero once fastrxd has claimed this slot. */
	std::atomic<uint32_t> active;

	/* Set when a client disconnects, cleared once fastrxd's reclaim thread has
	 * drained the descriptors it abandoned and released their frames.  The slot
	 * cannot be handed to a new client while this is set: reusing it early would
	 * leak every frame still referenced by the old tenant's unread descriptors. */
	std::atomic<uint32_t> draining;

	uint32_t client_id;  /* index of this slot in clients[] */
	uint64_t dispatched; /* packets handed to this client */

	/* The client sets this once its consuming thread is actually running. */
	std::atomic<uint32_t> ready;

	struct fastrxd_desc_ring descs; /* fastrxd -> client */
	struct fastrxd_return_ring returns; /* client -> fastrxd */
};

/* Control region layout, mapped from ctl_fd at offset 0. */
struct fastrxd_ctl {
	uint32_t abi_version;

	struct fastrxd_client_slot clients[FASTRXD_MAX_CLIENTS];

	/* Per-frame ownership mask: bit c is set while client c still owes a
	 * release on this frame.  Ingest stores the recipient set at dispatch, each
	 * client clears its own bit after copying, and whoever clears the last bit
	 * returns the frame. */
	alignas(FASTRXD_CACHELINE) std::atomic<uint32_t> frame_owners[FASTRXD_NUM_FRAMES];
};

/* Sent alongside (umem_memfd, ctl_memfd) via SCM_RIGHTS.  The client needs
 * these dimensions to map the UMEM and control regions. */
struct fastrxd_setup_reply {
	uint32_t abi_version;     /* must equal FASTRXD_ABI_VERSION */
	uint32_t client_id;       /* this client's slot index in fastrxd_ctl */
};

/* On-disk format for fastrx PacketWriter / PacketFile. Layout:
 *
 *   [ file header, FASTRX_FILE_HEADER_BYTES total ]     offset 0
 *   [ record 0 ][ record 1 ] ...                        fixed stride
 *   [ zero padding to a 4 KiB boundary ]                O_DIRECT tail
 *
 * A record is the wire header as received, followed by the module's first
 * `channels` I/Q pairs, then padding to record_stride.  A pipe carries
 * SAMPLES_PER_PIPELINE consecutive channels of a module, so this is pipes
 * 1..ceil(channels / SAMPLES_PER_PIPELINE) back to back, every block whole
 * except the last, which holds the remainder -- and the payload is one
 * contiguous (channels, 2) int16 array per record, sliceable as a whole or
 * per pipe.
 *
 * channels is what the receiver chose to keep, not what the transmitter
 * sent: it is fixed for the whole file so that every record has the same
 * stride and a reader can hand out strided views without parsing.  A pipe
 * the layout needs but a packet's pipe_snapshot lacks is zero-filled, so the
 * timeline stays contiguous; the record's own header says which blocks are
 * real.  The wire geometry is not repeated here for the same reason: every
 * record's own header carries samples_per_packet and pipe_snapshot. */

#define FASTRX_FILE_MAGIC        0x58464843u  /* "CHFX" when read as bytes */
#define FASTRX_FILE_VERSION      2            /* 2: (samples_per_pipe, pipe_mask) -> channels */
#define FASTRX_FILE_HEADER_BYTES 4096

struct fastrx_file_header {
	uint32_t magic;            /* FASTRX_FILE_MAGIC */
	uint32_t version;          /* FASTRX_FILE_VERSION */

	uint32_t record_stride;    /* bytes per record, including padding */
	uint16_t channels;         /* I/Q pairs per record: the module's first
	                            * that many (see above); receiver-side, to
	                            * bound disk use (PacketWriter channels=) */

	/* Zero-initialized; rewritten with the true count when it closes
	 * cleanly. */
	uint64_t num_records;

	/* The rest of the header block, up to FASTRX_FILE_HEADER_BYTES, is
	 * reserved and written as zero. */
} PACKED;

static_assert(sizeof(struct fastrx_file_header) == 22,
              "file header layout no longer matches the disk format");

# RFC 5979 router walkthrough: from the token view to the expert view

This is a visual companion to [RFC 5979](5979-MoESparseComputeRFC.md), Path A (chunked prefill). It follows the router ops A11 to A17w and one step of the routed-expert loop A21t to A32 on a toy routing, with every tensor drawn as sticks. Op numbers, shapes and precisions are the RFC's.

Sizes are per prefill chunk: `Tq` = 8192 tokens through the router and expert loop of one MoE layer, with `E` = 128 experts, `K` = 8 experts per token, tiles of `G` = 512 slots and `g` tiles per loop step (e.g. 4). The toy uses `Tq` = 8, `E` = 4, `K` = 2, `G` = 4, `g` = 2, and draws a stick with 4 lanes (a real stick holds 32 fp32/int32 or 64 df16 elements).

## The two views

The router produces a token view: for each token, its `K` experts and their weights. The expert loop needs an expert view: for each expert, the tokens routed to it, padded to tiles of `G`. How many tokens an expert gets is data-dependent, anywhere from 0 to `Tq`; in the toy below it is 7, 4, 5 and 0, so 2, 1, 2 and 0 tiles. The router packs the tiles of all experts into one tile list, and the loop runs `g` tiles per step.

![Token view and expert view of the toy routing](assets/router-views.svg)

## The whole-stick rule

Gathers and scatters move whole sticks. An element that has to be placed on its own must first fill a stick, so it is replicated across a dummy dim. Two broadcast reads appear in the router: scale −1 reuses a whole stick along a dim the operand does not have, and scale −2 spreads lane 0 of a sparse stick across all lanes. The index-to-address conversions (`idx2Addr`) are not ops of the frontend: the backend inserts each one right in front of the gather, scatter or indirect access that consumes it. They are drawn dashed throughout and named after their consumer with an `i` suffix.

![Stick kinds, broadcast reads and the backend-inserted conversion style](assets/router-sticks.svg)

## Dataflow

The router runs once per prefill chunk. Its outputs feed the expert loop: `tok_dst` (the packed tile list of token ids), `exp_list` (the expert of each tile), `w_dummy` (the routing weights as one stick per (expert, token)), `x_pad`, `moe_out` (one buffer per slot) and the loop bound `n_steps`.

![Router dataflow, once per prefill chunk](assets/router-dataflow.svg)

The loop runs `n_steps` = ⌈`T/g`⌉ steps, where `T` is the number of tiles. Step `s` runs tiles `s·g + k` in slots `k`: its token ids `tok` and expert ids `ex`, and the indexes derived from them, go directly to the gathers, the scatter and the weight accesses; the backend inserts one conversion in front of each of them.

![Expert loop dataflow, one step](assets/router-loop.svg)

## Router, step by step

### A12 to A12d: tiles and their positions in the tile list

A12 `count_non_zero_div_ceil` counts the tokens of each expert and gives its number of tiles, `nt[e] = ⌈cnt[e]/G⌉`; an expert with no token has no tile. A12a puts each expert's count in its own stick, and A12b compares it with the constant tile indexes `c = 0 .. Tq/G − 1`: `tile_ind [E, Tq/G, 32]` has one stick per tile candidate, 1 for a tile that exists. A12c `non_zero_pos_to_idx` scans the candidates expert after expert and gives each tile its position in the packed tile list; candidates that are not tiles get `padval` = `E·Tq/G`, a sink row. A12d counts the tiles and divides by `g`: `n_steps`, the bound of the expert loop. At real size this is 2,048 candidates, against A11's 1,048,576 entries.

![A12 to A12d on the toy routing](assets/router-step-a12.svg)

### A11 and A13: every entry's address in the packed tile list

A11 `non_zero_pos_to_idx` scans `score` along `Tq`, independently per expert lane, and gives each selected entry its slot in the expert's list. Entries that are not selected get `padval` = −∞. A12e multiplies each expert's first tile position by `G`, and A12f restickifies it to `seed [1, E]`: the expert's first slot in the packed list. A13 adds the seed, broadcast over `Tq` (a scale −1 read), so `key = seed[e] + slot` is the entry's address in the packed list, and each expert's tiles follow the previous expert's. −∞ stays −∞, so A15 can never pick an unselected entry; this is why `padval` must be −∞. `key` is exact in fp32 (below the list size, 133,120 at real size).

![A11 and A13 on the toy routing](assets/router-step-a11-a13.svg)

### A14 and A15: from the token view to the expert view

A14 restickifies `key` so that `E` runs across sticks, as A3 does before A4. A15 `topk` (values, `K`, dim `E`) then keeps, for each token, its `K` finite keys: exactly the addresses of its selected entries. Their order within a token does not matter. `addr_k [Tq, K]` fp32 is the token view of where each entry goes in the expert view.

![A14 and A15 on the toy routing](assets/router-step-a14-a15.svg)

### A17a: every slot starts as the pad token

A17a initializes the packed tile list `tok_dst [Tq·K + (E+g)·G, 32]` int32: tile `j` is rows `[j·G, (j+1)·G)`, and every slot holds the pad token `Tq`. Slots past `cnt[e]` therefore need no masking later, and the tiles past the last real one, which fill up the last step, are all-pad. The RFC recommends a broadcast copy of a `[1,32]` constant (one device kernel). At real size the list is 133,120 rows, 16 MB.

![A17a on the toy sizes](assets/router-step-a17a.svg)

### A17bi and A17b: one stick store per real (token, expert) pair

A17b scatters the token ids into `tok_dst`, with `addr_k` (A15) as its index. Each stored element must be a whole stick, so the source is the constant `tok_ids [Tq, 1, 32]` int32, the token id replicated in its own stick and broadcast over `K`. In front of A17b the backend inserts A17bi, which converts `addr_k` into stick addresses: `Tq·K` = 65,536 entries, int32 output from an fp32 input. A17b makes one store per real (token, expert) pair, 65,536 stores at real size, none into a sink. Slots it does not write keep the pad token from A17a.

![A17bi and A17b on the toy routing](assets/router-step-a17b.svg)

### A17c, A17di and A17d: the expert of every tile

A17c initializes `exp_list [E·Tq/G + 1, 32]` int32 with expert 0. A17d scatters the constant `tile_eid [E, Tq/G, 32]`, expert id `e` replicated in its own stick, with `tile_pos` (A12c) as its index; the backend converts `tile_pos` in front of it (A17di, fp32 input). Row `j` of `exp_list` is then the expert of tile `j`; candidates that are not tiles land in the sink row. The all-pad tiles that fill up the last step keep expert 0: their tokens read zero rows and write the sink, so any expert works. At real size this is 2,048 stores, 256 KB.

![A17c, A17di and A17d on the toy routing](assets/router-step-a17cd.svg)

### A17w: routing weights as one stick per (expert, token)

A17w restickifies `w_pad [Tq+16, E]` df16 (A8 with 16 zero rows appended; row `Tq` is the pad token's zero row) into `w_dummy [E, Tq+16, 64]` df16: one replicated stick per (expert, token) weight, experts outermost, so the weights of expert `e` are rows `e·(Tq+16) + tok`. The loop can then fetch a token's weight for its slot's expert as a single stick (A28). Appending 16 rows rather than 1 keeps the work split evenly over all cores; rows past `Tq` are never read. The toy draws only the pad row `Tq`.

![A17w on the toy routing](assets/router-step-a17w.svg)

## Expert loop, one step

### A21t and A21e: the step's token ids and experts

Step `s` runs tiles `s·g .. s·g + g − 1`, rows `[s·g·G, (s+1)·g·G)` of `tok_dst`: contiguous and stick-aligned, since `G` is a multiple of the stick. A21t restickifies their lane 0 into `tok [g, G]` int32, and A21e restickifies lane 0 of the same `g` rows of `exp_list` into `ex [g]` int32. Slots past `cnt[e]` already hold the pad token, so `tok` is used as is. In the toy, step 1 runs tiles 2 and 3: `tok` = 1, 3, 5, 7 | 0, 2, 4, 6 and `ex` = 1, 2.

![A21t and A21e on the toy routing](assets/router-step-a21t.svg)

### A22 to A32: the indirect accesses of one step

A21m and A21w build `wid = ex·(Tq+16) + tok`, the row of `w_dummy` holding each token's weight for its slot's expert, and A21o builds `oid = tok + k·(Tq+1)`, the row of the slot's own `moe_out` buffer. A22 gathers `x_pad` rows by `tok`; A23, A24 and A27 run the expert FFN of the `g` slots as one batched matmul, slot `k` with the weights of expert `ex[k]`; A28 gathers `w_dummy` sticks by `wid`; A30 and A32 gather and scatter the slots' `moe_out` rows by `oid`. The backend inserts one conversion in front of each: A22i (base `x_pad`, `g·G` entries), A23i, A24i and A27i (bases `W_gate`, `W_up`, `W_down`, `g` entries), A28i (base `w_dummy`, `g·G` entries), A30i and A32i (base `moe_out`, `g·G` entries). Each slot has its own `moe_out`, because two slots of one step can hold the same token; the buffers are summed after the loop (A32s). The pad token reads the zero row `Tq` of `x_pad` and writes the sink row `Tq` of the slot's buffer, so its results are discarded.

![Indexes and indirect accesses of one step](assets/router-step-loop.svg)

## Index-to-address conversions at a glance

| Conversion | In front of | Input | Output | Entries | Runs |
|---|---|---|---|---|---|
| A17bi | A17b (scatter) | `addr_k [Tq, K]` fp32 (A15) | `[Tq, K]` int32 (input fp32) | `Tq·K` = 65,536 | once per prefill chunk |
| A17di | A17d (scatter) | `tile_pos [E, Tq/G, 32]` fp32 (A12c) | `[E, Tq/G, 32]` int32 (input fp32) | `E·Tq/G` = 2,048 | once per prefill chunk |
| A22i | A22 (gather `x_pad`) | `tok [g, G]` int32 (A21t) | `[g, G]` int32 | `g·G` | per step |
| A23i, A24i, A27i | A23, A24, A27 (weights) | `ex [g]` int32 (A21e) | `[g]` int32 | `g` | per step |
| A28i | A28 (gather `w_dummy`) | `wid [g, G]` int32 (A21w) | `[g, G]` int32 | `g·G` | per step |
| A30i | A30 (gather `moe_out`) | `oid [g, G]` int32 (A21o) | `[g, G]` int32 | `g·G` | per step |
| A32i | A32 (scatter `moe_out`) | `oid [g, G]` int32 (A21o) | `[g, G]` int32 | `g·G` | per step |

All of them are inserted by the backend; the frontend emits the gathers, scatters and weight accesses with their index tensors.

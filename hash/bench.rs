#![doc = r#"# StringWars: Hash

Hashing benchmarks: stateless, stateful and checksum digests over the working set.

- `STRINGWARS_COLLISIONS=1` also reports collision rates; off by default because
  deduplicating a large corpus costs gigabytes. Rust only.

  `cityhash` is x86_64-only and is skipped elsewhere.

```sh
STRINGWARS_DATASET=README.md cargo bench --features bench_hash --bench bench_hash
```
"#]
use std::collections::HashSet;
use std::hash::{BuildHasher, Hasher};
use std::hint::black_box;
use std::process::ExitCode;

use bit_set::BitSet;
use stringtape::{BytesTape, BytesTapeView};

use ahash::RandomState as AHashState;
use ring::digest as ring_digest;
use sha2::{Digest, Sha256};
use stringzilla as sz;
use wyhash::wyhash;
use xxhash_rust::xxh3::xxh3_64;

use stringwars::{
    expect_ok, finish, install_panic_hook, log_timing_overhead, measure, note_unavailable,
    print_machine, resolve_dataset, Bytes, Collisions, MeasureSpec, Outcome, ResultExt, Settings,
    Status, Unit, WorkUnits,
};

/// Benchmarks one stateless hash that produces a `u64` result: runs `bench_each_token` for
/// throughput and, when unique tokens are available, prints the collision rate.
///
/// Exceptions left inline: `crc32fast::hash` (returns `u32`, closure shape differs) and
/// the `#[cfg(target_arch = "x86_64")]` `cityhash` block (cfg-gated, must stay inline).
fn bench_stateless_hash<HashFn: Fn(&[u8]) -> u64 + Copy>(
    settings: &Settings,
    name: &str,
    work: WorkUnits,
    slices: &[&[u8]],
    unique_tokens: &[&[u8]],
    hash_fn: HashFn,
) {
    let outcome = bench_each_token(settings, name, slices, work, |token| {
        let _ = black_box(hash_fn(token));
    });
    if !unique_tokens.is_empty() && outcome.status != Status::Filtered {
        print_collision_rate(unique_tokens, hash_fn);
    }
}

/// Times one stateless hash over the whole working set.
///
/// A pass is one complete traversal, so the mixture of token lengths is identical
/// in every sample and cancels exactly, and the work is declared once instead of
/// being accumulated per call.
fn bench_each_token<HashOne: FnMut(&[u8])>(
    settings: &Settings,
    name: &str,
    tokens: &[&[u8]],
    work: WorkUnits,
    mut hash_one: HashOne,
) -> Outcome {
    measure(settings, name, MeasureSpec::new(Unit::Bytes, work), || {
        for token in tokens {
            hash_one(black_box(token));
        }
    })
}

/// Counts collisions for a given hash function using a bitset sized to the number of unique tokens
fn count_collisions<F>(unique_tokens: &[&[u8]], hash_fn: F) -> usize
where
    F: Fn(&[u8]) -> u64,
{
    if unique_tokens.is_empty() {
        return 0;
    }

    let table_size = unique_tokens.len();
    let mut bitset = BitSet::with_capacity(table_size);
    let mut collisions = 0;

    for token in unique_tokens {
        let hash = hash_fn(token);
        let bit_pos = (hash as usize) % table_size;
        collisions += !bitset.insert(bit_pos) as usize;
    }

    collisions
}

/// Calculate and print collision rate for a hash function using a bitset matching the unique token count
fn print_collision_rate<F>(unique_tokens: &[&[u8]], hash_fn: F)
where
    F: Fn(&[u8]) -> u64,
{
    let n_unique = unique_tokens.len();
    if n_unique == 0 {
        return;
    }

    let collisions = count_collisions(unique_tokens, hash_fn);
    let rate = (collisions as f64 / n_unique as f64) * 100.0;

    println!(
        "                        collisions: {:.2}% ({} collisions across {} buckets)",
        rate, collisions, n_unique
    );
}

/// Unique tokens for the collision tables, empty unless `STRINGWARS_COLLISIONS` asks for them.
/// Deduplicating a large corpus costs gigabytes, so it is opt-in — and paid once for
/// the whole run rather than once per section.
fn unique_tokens<'a>(slices: &[&'a [u8]], collisions: Collisions) -> Vec<&'a [u8]> {
    if collisions == Collisions::Skip {
        return Vec::new();
    }
    println!("\nComputing unique tokens for collision detection...");
    let unique_set: HashSet<&[u8]> = slices.iter().copied().collect();
    unique_set.into_iter().collect()
}

/// Announces the collision table that the rows below it will populate.
fn announce_collisions(unique_tokens: &[&[u8]], total: usize) {
    if !unique_tokens.is_empty() {
        println!(
            "Collision statistics for {} unique tokens (from {} total):",
            unique_tokens.len(),
            total
        );
    }
}

/// Benchmarks stateless hashes, hashing one token per call and cycling the dataset.
fn bench_stateless(
    settings: &Settings,
    work: WorkUnits,
    slices: &[&[u8]],
    unique_tokens: &[&[u8]],
) {
    announce_collisions(unique_tokens, slices.len());

    bench_stateless_hash(
        settings,
        "stateless/stringzilla::hash",
        work,
        slices,
        unique_tokens,
        |token| sz::hash(token),
    );

    // Benchmark: SipHash via `std::DefaultHasher`
    let std_builder = std::collections::hash_map::RandomState::new();
    bench_stateless_hash(
        settings,
        "stateless/std::DefaultHasher::hash_one",
        work,
        slices,
        unique_tokens,
        |token| std_builder.hash_one(token),
    );

    // Benchmark: aHash
    let hash_builder = AHashState::with_seed(42);
    bench_stateless_hash(
        settings,
        "stateless/ahash::hash_one",
        work,
        slices,
        unique_tokens,
        |token| hash_builder.hash_one(token),
    );

    bench_stateless_hash(
        settings,
        "stateless/xxh3::xxh3_64",
        work,
        slices,
        unique_tokens,
        xxh3_64,
    );

    bench_stateless_hash(
        settings,
        "stateless/wyhash::wyhash",
        work,
        slices,
        unique_tokens,
        |token| wyhash(token, 42),
    );

    // Benchmark: FoldHash
    let foldhash_builder = foldhash::fast::RandomState::default();
    bench_stateless_hash(
        settings,
        "stateless/foldhash::hash_one",
        work,
        slices,
        unique_tokens,
        |token| foldhash_builder.hash_one(token),
    );

    // Benchmark: CRC32 — left inline because `crc32fast::hash` returns `u32`, so the
    // bench closure black-boxes a `u32` while the collision closure casts to `u64`;
    // the two-closure shapes differ from `bench_stateless_hash`.
    let outcome = bench_each_token(
        settings,
        "stateless/crc32fast::hash",
        slices,
        work,
        |token| {
            let _ = black_box(crc32fast::hash(token));
        },
    );
    if !unique_tokens.is_empty() && outcome.status != Status::Filtered {
        print_collision_rate(unique_tokens, |token_bytes| {
            crc32fast::hash(token_bytes) as u64
        });
    }

    bench_stateless_hash(
        settings,
        "stateless/murmurhash32::murmurhash3",
        work,
        slices,
        unique_tokens,
        |token| murmurhash32::murmurhash3(token) as u64,
    );

    // Inline because a cfg gate cannot sit on a bare call expression.
    #[cfg(not(target_arch = "x86_64"))]
    note_unavailable("stateless/cityhash::city_hash_64", "x86_64 only");
    #[cfg(target_arch = "x86_64")]
    {
        let outcome = bench_each_token(
            settings,
            "stateless/cityhash::city_hash_64",
            slices,
            work,
            |token| {
                let _ = black_box(cityhash::city_hash_64(token));
            },
        );
        if !unique_tokens.is_empty() && outcome.status != Status::Filtered {
            print_collision_rate(unique_tokens, |token_bytes| {
                cityhash::city_hash_64(token_bytes)
            });
        }
    }

    if !unique_tokens.is_empty() {
        println!();
    }
}

/// Benchmarks checksum hashes including cryptographic hashes and reference bounds.
fn bench_checksum(settings: &Settings, work: WorkUnits, slices: &[&[u8]], unique_tokens: &[&[u8]]) {
    announce_collisions(unique_tokens, slices.len());

    bench_each_token(
        settings,
        "checksum/stringzilla::bytesum",
        slices,
        work,
        |token| {
            let _ = black_box(sz::bytesum(token));
        },
    );

    let outcome = bench_each_token(settings, "checksum/blake3::hash", slices, work, |token| {
        let _ = black_box(blake3::hash(token));
    });
    if !unique_tokens.is_empty() && outcome.status != Status::Filtered {
        print_collision_rate(unique_tokens, |token_bytes| {
            let hash = blake3::hash(token_bytes);
            let bytes = hash.as_bytes();
            u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])
        });
    }

    let outcome = bench_each_token(settings, "checksum/sha2::Sha256", slices, work, |token| {
        let mut hasher = Sha256::new();
        hasher.update(token);
        let _ = black_box(hasher.finalize());
    });
    if !unique_tokens.is_empty() && outcome.status != Status::Filtered {
        print_collision_rate(unique_tokens, |token_bytes| {
            let mut hasher = Sha256::new();
            hasher.update(token_bytes);
            let result = hasher.finalize();
            u64::from_le_bytes([
                result[0], result[1], result[2], result[3], result[4], result[5], result[6],
                result[7],
            ])
        });
    }

    let outcome = bench_each_token(settings, "checksum/ring::SHA256", slices, work, |token| {
        let _ = black_box(ring_digest::digest(&ring_digest::SHA256, token));
    });
    if !unique_tokens.is_empty() && outcome.status != Status::Filtered {
        print_collision_rate(unique_tokens, |token_bytes| {
            let digest = ring_digest::digest(&ring_digest::SHA256, token_bytes);
            let bytes = digest.as_ref();
            u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])
        });
    }

    let outcome = bench_each_token(
        settings,
        "checksum/stringzilla::Sha256::hash",
        slices,
        work,
        |token| {
            let _ = black_box(sz::Sha256::hash(token));
        },
    );
    if !unique_tokens.is_empty() && outcome.status != Status::Filtered {
        print_collision_rate(unique_tokens, |token_bytes| {
            let digest = sz::Sha256::hash(token_bytes);
            u64::from_le_bytes([
                digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6],
                digest[7],
            ])
        });
    }

    // A batch retires when its longest member does, so the distance between dataset order and
    // length order is what length skew costs.
    bench_lane_batches(settings, "checksum/stringzilla::sha256_multistate_update", slices);
    let mut sorted_by_length: Vec<&[u8]> = slices.to_vec();
    sorted_by_length.sort_by_key(|token| token.len());
    bench_lane_batches(
        settings,
        "checksum/stringzilla::sha256_multistate_update<sorted>",
        &sorted_by_length,
    );

    if !unique_tokens.is_empty() {
        println!();
    }
}

/// How many messages the multi-state SHA256 hasher advances together, one per lane.
const SHA256_LANES: usize = 16;

/// Times SHA256 over consecutive batches of `SHA256_LANES` tokens, one lane per token. Hashing one
/// message is a serial dependency chain however wide the machine is; independent messages compress
/// in parallel lanes instead. A trailing partial batch is left out of the pass and of its work.
fn bench_lane_batches(settings: &Settings, name: &str, tokens: &[&[u8]]) {
    let batched = &tokens[..tokens.len() - tokens.len() % SHA256_LANES];
    if batched.is_empty() {
        note_unavailable(name, "fewer tokens than lanes");
        return;
    }
    let work = WorkUnits::new(
        batched.len() as u64,
        Bytes(batched.iter().map(|token| token.len() as u64).sum()),
    );
    let initial_hasher = sz::Sha256::new();
    let mut lane_hashers = [initial_hasher; SHA256_LANES];
    let mut digests = [[0u8; sz::SHA256_DIGEST_LENGTH]; SHA256_LANES];
    measure(settings, name, MeasureSpec::new(Unit::Bytes, work), || {
        for batch in batched.chunks_exact(SHA256_LANES) {
            lane_hashers.fill(initial_hasher);
            expect_ok(sz::sha256_multistate_update(
                &mut lane_hashers,
                black_box(batch),
            ));
            expect_ok(sz::sha256_multistate_digest(&lane_hashers, &mut digests));
            black_box(&digests);
        }
    });
}

/// Benchmarks stateful hashes, streaming the whole dataset through one hasher per pass and
/// cycling passes until the time limit. The per-call unit is one full streaming pass, so the deadline
/// check after each call bounds overshoot to a single pass.
fn bench_stateful(settings: &Settings, view: &BytesTapeView<'_, u64>, total_bytes: Bytes) {
    measure(
        settings,
        "stateful/stringzilla::Hasher",
        MeasureSpec::new(Unit::Bytes, WorkUnits::bytes(total_bytes)),
        || {
            let mut hasher = sz::Hasher::new(0);
            for token in view {
                hasher.write(token);
            }
            black_box(hasher.finish());
        },
    );

    // Benchmark: SipHash via `std::DefaultHasher`
    let std_builder = std::collections::hash_map::RandomState::new();
    measure(
        settings,
        "stateful/std::DefaultHasher",
        MeasureSpec::new(Unit::Bytes, WorkUnits::bytes(total_bytes)),
        || {
            let mut aggregate = std_builder.build_hasher();
            for token in view {
                aggregate.write(token);
            }
            black_box(aggregate.finish());
        },
    );

    // Benchmark: aHash
    let ahash_state = AHashState::with_seed(42);
    measure(
        settings,
        "stateful/ahash::AHasher",
        MeasureSpec::new(Unit::Bytes, WorkUnits::bytes(total_bytes)),
        || {
            let mut aggregate = ahash_state.build_hasher();
            for token in view {
                aggregate.write(token);
            }
            black_box(aggregate.finish());
        },
    );

    // Benchmark: FoldHash
    let foldhash_state = foldhash::fast::RandomState::default();
    measure(
        settings,
        "stateful/foldhash::FoldHasher",
        MeasureSpec::new(Unit::Bytes, WorkUnits::bytes(total_bytes)),
        || {
            let mut aggregate = foldhash_state.build_hasher();
            for token in view {
                aggregate.write(token);
            }
            black_box(aggregate.finish());
        },
    );

    measure(
        settings,
        "stateful/crc32fast::Hasher",
        MeasureSpec::new(Unit::Bytes, WorkUnits::bytes(total_bytes)),
        || {
            let mut hasher = crc32fast::Hasher::new();
            for token in view {
                hasher.update(token);
            }
            black_box(hasher.finalize());
        },
    );
}

fn main() -> ExitCode {
    install_panic_hook();
    print_machine();
    let settings = Settings::read("hash");
    settings.print();

    let tape = resolve_dataset(&settings).unwrap_nice();

    // One pass is one traversal of the working set; declared once, never accumulated.
    let work = WorkUnits::new(
        tape.len() as u64,
        Bytes(tape.iter().map(|t| t.len() as u64).sum()),
    );
    log_timing_overhead(&settings);

    // One compacted copy of the working set, shared by all three sections. Each used to
    // build its own, so the run paid three full corpus copies to measure the same bytes.
    let mut tokens_tape = BytesTape::<u64>::new();
    tokens_tape
        .extend(tape.iter())
        .expect("Failed to create BytesTape");
    let view = tokens_tape.view();
    let slices: Vec<&[u8]> = (&view).into_iter().collect();
    let unique = unique_tokens(&slices, settings.collisions);

    println!("# stateless");
    bench_stateless(&settings, work, &slices, &unique);

    println!("# stateful");
    bench_stateful(&settings, &view, work.bytes);

    println!("# checksum");
    bench_checksum(&settings, work, &slices, &unique);

    finish()
}

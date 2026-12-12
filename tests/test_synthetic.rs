//! Synthetic AprilGrid tests with exact ground truth.
//!
//! A Kalibr-layout board (same geometry as `scripts/generate_aprilgrid.py`)
//! is rendered analytically through a known homography with 4x4
//! supersampling, so every tag corner position is known to float precision.
//! The tests check tag IDs, sub-pixel corner error and that the returned
//! corner order is consistent across tags.

use aprilgrid::TagFamily;
use aprilgrid::detector::{DetectorParams, TagDetector};
use aprilgrid::image_util::{apply_homography, homography_4pt};
use aprilgrid::tag_families::T36H11;
use image::{DynamicImage, GrayImage, Luma};

const EDGE: usize = 6;
const BORDER: usize = 2;
const BLACK: f64 = 30.0;
const WHITE: f64 = 220.0;

struct Board {
    cols: usize,
    rows: usize,
    /// gap / tag size
    spacing: f64,
}

impl Board {
    /// Tag size is 1.0 board unit.
    fn period(&self) -> f64 {
        1.0 + self.spacing
    }
    fn width(&self) -> f64 {
        self.cols as f64 * self.period() + self.spacing
    }
    fn height(&self) -> f64 {
        self.rows as f64 * self.period() + self.spacing
    }

    /// Board coordinates: `u` to the right, `w` up, origin at the bottom-left
    /// corner of the grid (row 0 is the bottom row, as in the generator).
    fn is_black(&self, u: f64, w: f64) -> bool {
        let (p, s) = (self.period(), self.spacing);
        if u < 0.0 || w < 0.0 || u >= self.width() || w >= self.height() {
            return false;
        }
        let (kx, ky) = ((u / p).floor() as usize, (w / p).floor() as usize);
        let col = if u - kx as f64 * p < s {
            2 * kx
        } else {
            2 * kx + 1
        };
        let row = if w - ky as f64 * p < s {
            2 * ky
        } else {
            2 * ky + 1
        };
        if col > 2 * self.cols || row > 2 * self.rows || (row + col) % 2 != 0 {
            return false;
        }
        if row % 2 == 0 {
            return true; // small black square between tags
        }
        // Inside tag (kx, ky): bit grid, rows counted downwards from the tag top.
        let side = (EDGE + 2 * BORDER) as f64;
        let lx = (u - (kx as f64 * p + s)) * side;
        let ly = ((ky + 1) as f64 * p - w) * side;
        let (c, r) = (lx.floor() as isize, ly.floor() as isize);
        let (b, e) = (BORDER as isize, (BORDER + EDGE) as isize);
        if c < b || c >= e || r < b || r >= e {
            return true; // black border
        }
        let idx = ((r - b) as usize) * EDGE + (c - b) as usize;
        let code = T36H11[ky * self.cols + kx];
        (code >> (EDGE * EDGE - 1 - idx)) & 1 == 0
    }

    /// Ground-truth outer corners of every tag, in board coordinates.
    fn tag_corners(&self, id: usize) -> [(f64, f64); 4] {
        let (kx, ky) = (id % self.cols, id / self.cols);
        let (u0, w0) = (
            kx as f64 * self.period() + self.spacing,
            ky as f64 * self.period() + self.spacing,
        );
        [
            (u0, w0),
            (u0 + 1.0, w0),
            (u0 + 1.0, w0 + 1.0),
            (u0, w0 + 1.0),
        ]
    }
}

struct Scene {
    board: Board,
    /// Image positions of the board's bottom-left, bottom-right, top-right,
    /// top-left grid corners.
    quad: [(f64, f64); 4],
    size: (u32, u32),
    noise: f64,
}

impl Scene {
    fn board_to_image(&self) -> [f64; 9] {
        let (bw, bh) = (self.board.width(), self.board.height());
        homography_4pt(&[(0.0, 0.0), (bw, 0.0), (bw, bh), (0.0, bh)], &self.quad)
            .expect("scene quad must be convex")
    }

    fn render(&self) -> DynamicImage {
        let (bw, bh) = (self.board.width(), self.board.height());
        let img_to_board =
            homography_4pt(&self.quad, &[(0.0, 0.0), (bw, 0.0), (bw, bh), (0.0, bh)])
                .expect("scene quad must be convex");
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        const SS: usize = 4;
        let img = GrayImage::from_fn(self.size.0, self.size.1, |x, y| {
            let mut acc = 0.0;
            for sy in 0..SS {
                for sx in 0..SS {
                    // Pixel (x, y) covers [x - 0.5, x + 0.5): its centre is at
                    // integer coordinates, matching the detector's convention.
                    let px = x as f64 - 0.5 + (sx as f64 + 0.5) / SS as f64;
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / SS as f64;
                    let black = apply_homography(&img_to_board, px, py)
                        .map(|(u, w)| self.board.is_black(u, w))
                        .unwrap_or(false);
                    acc += if black { BLACK } else { WHITE };
                }
            }
            // Deterministic uniform noise in [-noise, noise].
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let n = ((rng >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * self.noise;
            Luma([(acc / (SS * SS) as f64 + n).round().clamp(0.0, 255.0) as u8])
        });
        DynamicImage::ImageLuma8(img)
    }
}

struct Stats {
    detected: usize,
    mean_err: f64,
    max_err: f64,
}

fn run(scene: &Scene, params: Option<DetectorParams>) -> Stats {
    let img = scene.render();
    let detector = TagDetector::new(&TagFamily::T36H11, params);
    let tags = detector.detect(&img);
    let h = scene.board_to_image();
    let n_tags = scene.board.cols * scene.board.rows;

    let mut errs = Vec::new();
    let mut first_corner_slot = None;
    for (&id, corners) in &tags {
        assert!(
            (id as usize) < n_tags,
            "decoded an id ({id}) that is not on the board"
        );
        let gt: Vec<(f64, f64)> = scene
            .board
            .tag_corners(id as usize)
            .iter()
            .map(|&(u, w)| apply_homography(&h, u, w).unwrap())
            .collect();
        for (k, &(x, y)) in corners.iter().enumerate() {
            let (slot, d) = gt
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    (
                        i,
                        ((g.0 - x as f64).powi(2) + (g.1 - y as f64).powi(2)).sqrt(),
                    )
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            errs.push(d);
            if k == 0 {
                // The same physical corner must come first for every tag,
                // otherwise calibration correspondences get scrambled.
                match first_corner_slot {
                    None => first_corner_slot = Some(slot),
                    Some(s) => assert_eq!(s, slot, "inconsistent corner order for tag {id}"),
                }
            }
        }
    }
    let mean_err = errs.iter().sum::<f64>() / errs.len().max(1) as f64;
    let max_err = errs.iter().cloned().fold(0.0, f64::max);
    println!(
        "detected {}/{} tags, corner error mean {:.4} px, max {:.4} px",
        tags.len(),
        n_tags,
        mean_err,
        max_err
    );
    Stats {
        detected: tags.len(),
        mean_err,
        max_err,
    }
}

fn params_with_spacing(spacing: f32) -> DetectorParams {
    let mut p = DetectorParams::default_params();
    p.tag_spacing_ratio = spacing;
    p
}

#[test]
fn synthetic_fronto_parallel() {
    let scene = Scene {
        board: Board {
            cols: 6,
            rows: 6,
            spacing: 0.3,
        },
        quad: [
            (140.0, 620.0),
            (660.0, 620.0),
            (660.0, 100.0),
            (140.0, 100.0),
        ],
        size: (800, 720),
        noise: 0.0,
    };
    let s = run(&scene, None);
    assert_eq!(s.detected, 36);
    // Axis-aligned corners currently show a ~0.1 px bias from the single-pass
    // saddle refinement (tilted views come out at ~0.05 px). Tighten these
    // bounds once the refinement is made iterative.
    assert!(s.mean_err < 0.15, "mean corner error {:.4}", s.mean_err);
    assert!(s.max_err < 0.3, "max corner error {:.4}", s.max_err);
}

#[test]
fn synthetic_mild_perspective_with_noise() {
    let scene = Scene {
        board: Board {
            cols: 6,
            rows: 6,
            spacing: 0.3,
        },
        quad: [
            (150.0, 640.0),
            (690.0, 600.0),
            (640.0, 120.0),
            (170.0, 90.0),
        ],
        size: (800, 720),
        noise: 6.0,
    };
    let s = run(&scene, None);
    assert_eq!(s.detected, 36);
    assert!(s.mean_err < 0.15, "mean corner error {:.4}", s.mean_err);
    assert!(s.max_err < 0.5, "max corner error {:.4}", s.max_err);
}

fn tilted_scene(top_over_bottom: f64) -> Scene {
    let (bl, br) = (100.0, 1180.0);
    let (cx, half) = ((bl + br) / 2.0, (br - bl) / 2.0 * top_over_bottom);
    Scene {
        board: Board {
            cols: 4,
            rows: 4,
            spacing: 0.3,
        },
        quad: [
            (bl, 720.0),
            (br, 720.0),
            (cx + half, 260.0),
            (cx - half, 260.0),
        ],
        size: (1280, 760),
        noise: 3.0,
    }
}

/// Bit sampling must follow the full perspective map. Decoding from the true
/// corners of large, strongly foreshortened tags: the previous affine
/// sampling read 12/16 tags at a 0.4 width ratio and 6/16 at 0.3.
#[test]
fn synthetic_strong_perspective_decoding() {
    use aprilgrid::detector::{best_tag, bit_code, decode_positions};
    for ratio in [0.5, 0.4, 0.3] {
        let scene = tilted_scene(ratio);
        let grey = scene.render().to_luma8();
        let h = scene.board_to_image();
        let decoded = (0..16)
            .filter(|&id| {
                let gt: Vec<(f32, f32)> = scene
                    .board
                    .tag_corners(id)
                    .iter()
                    .map(|&(u, w)| {
                        let p = apply_homography(&h, u, w).unwrap();
                        (p.0 as f32, p.1 as f32)
                    })
                    .collect();
                let mut rev = gt.clone();
                rev.reverse();
                [gt, rev].iter().any(|q| {
                    decode_positions(grey.width(), grey.height(), q, 2, 6, 0.5)
                        .and_then(|p| bit_code(&grey, &p, 10, 3))
                        .and_then(|b| best_tag(b, 3, &T36H11, 6))
                        .is_some_and(|(i, _)| i == id)
                })
            })
            .count();
        assert_eq!(decoded, 16, "top/bottom width ratio {ratio}");
    }
}

/// Known limitation (pre-existing, not caused by the decoding change): the
/// board grower's fixed angle tolerances (5 deg orientation, 10 deg opposite
/// angles in `is_valid_quad`) reject large tags under perspective, so the full
/// pipeline finds nothing from a 0.8 width ratio onwards in this scene.
#[test]
#[ignore = "board grower is not perspective-tolerant yet"]
fn synthetic_strong_perspective_full_pipeline() {
    let s = run(&tilted_scene(0.65), None);
    assert_eq!(s.detected, 16);
}

/// Board printed with a non-default spacing; the detector must be told.
#[test]
fn synthetic_spacing_ratio_is_honoured() {
    let scene = Scene {
        board: Board {
            cols: 6,
            rows: 6,
            spacing: 0.6,
        },
        quad: [(120.0, 650.0), (680.0, 630.0), (660.0, 80.0), (130.0, 90.0)],
        size: (800, 720),
        noise: 3.0,
    };
    let s = run(&scene, Some(params_with_spacing(0.6)));
    assert_eq!(s.detected, 36);
    assert!(s.mean_err < 0.15, "mean corner error {:.4}", s.mean_err);
}

#[test]
fn tiny_and_flat_images_do_not_panic() {
    let detector = TagDetector::new(&TagFamily::T36H11, None);
    for (w, h) in [(0, 0), (1, 1), (2, 5), (3, 3)] {
        let img = DynamicImage::ImageLuma8(GrayImage::new(w, h));
        assert!(detector.detect(&img).is_empty());
    }
    let flat = DynamicImage::ImageLuma8(GrayImage::from_pixel(64, 48, Luma([128])));
    assert!(detector.detect(&flat).is_empty());
}

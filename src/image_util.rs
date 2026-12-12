use faer::linalg::solvers::SolveLstsqCore;
use image::{GenericImage, GenericImageView};
pub type GrayImagef32 = image::ImageBuffer<image::Luma<f32>, Vec<f32>>;

/// Tag-space coordinates of the four quad corners, in the same order the
/// detector supplies image corners. Bit centres sit on integer coordinates
/// `0..side_bits`, so the tag outline is at `-margin` / `side_bits - 1 + margin`.
fn tag_source_corners(side_bits: u8, margin: f64) -> [(f64, f64); 4] {
    let hi = side_bits as f64 - 1.0 + margin;
    [(-margin, -margin), (-margin, hi), (hi, hi), (hi, -margin)]
}

/// Solve an 8x8 linear system in place with partial pivoting.
/// Returns `None` if the system is (numerically) singular.
#[allow(clippy::needless_range_loop)]
fn solve8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let piv = (col..8).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..8 {
            let f = a[row][col] / a[col][col];
            for k in col..8 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut s = b[row];
        for k in row + 1..8 {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Exact homography mapping `src[i]` to `dst[i]` (row-major, `h[8] == 1`).
///
/// `dst` is normalised (centroid to the origin, mean distance sqrt(2)) before
/// solving, so pixel-scale coordinates stay well conditioned. Returns `None`
/// for degenerate quads (three collinear points and similar cases).
pub fn homography_4pt(src: &[(f64, f64); 4], dst: &[(f64, f64); 4]) -> Option<[f64; 9]> {
    let (cx, cy) = dst
        .iter()
        .fold((0.0, 0.0), |(ax, ay), p| (ax + p.0 / 4.0, ay + p.1 / 4.0));
    let mean_d = dst
        .iter()
        .map(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt())
        .sum::<f64>()
        / 4.0;
    if mean_d.is_nan() || mean_d <= 1e-9 {
        return None;
    }
    let s = std::f64::consts::SQRT_2 / mean_d;

    // A visible square always projects to a strictly convex quad. Rejecting
    // anything else catches collinear / self-intersecting inputs, for which the
    // 8x8 system can still be solvable but yields a singular H.
    let norm: [(f64, f64); 4] = std::array::from_fn(|i| ((dst[i].0 - cx) * s, (dst[i].1 - cy) * s));
    let crosses: [f64; 4] = std::array::from_fn(|i| {
        let (p0, p1, p2) = (norm[i], norm[(i + 1) % 4], norm[(i + 2) % 4]);
        (p1.0 - p0.0) * (p2.1 - p1.1) - (p1.1 - p0.1) * (p2.0 - p1.0)
    });
    let convex = crosses.iter().all(|&c| c > 1e-9) || crosses.iter().all(|&c| c < -1e-9);
    if !convex {
        return None;
    }

    let mut a = [[0.0f64; 8]; 8];
    let mut b = [0.0f64; 8];
    for i in 0..4 {
        let (x, y) = src[i];
        let (u, v) = norm[i];
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
        b[2 * i] = u;
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
        b[2 * i + 1] = v;
    }
    let n = solve8(a, b)?;
    // Undo the normalisation: H = T^-1 * Hn, with T^-1 = [[1/s,0,cx],[0,1/s,cy],[0,0,1]].
    let (g, h, k) = (n[6], n[7], 1.0);
    Some([
        n[0] / s + cx * g,
        n[1] / s + cx * h,
        n[2] / s + cx * k,
        n[3] / s + cy * g,
        n[4] / s + cy * h,
        n[5] / s + cy * k,
        g,
        h,
        k,
    ])
}

/// Apply a row-major homography to a point. Returns `None` if the point maps
/// to (or near) the line at infinity.
pub fn apply_homography(h: &[f64; 9], x: f64, y: f64) -> Option<(f64, f64)> {
    let w = h[6] * x + h[7] * y + h[8];
    if w.abs() < 1e-12 {
        return None;
    }
    Some((
        (h[0] * x + h[1] * y + h[2]) / w,
        (h[3] * x + h[4] * y + h[5]) / w,
    ))
}

/// Homography from tag space (bit-grid coordinates) to the image quad.
///
/// Solved exactly from the 4 correspondences in f64. Falls back to the affine
/// fit if the quad is degenerate.
pub fn tag_homography(corners: &[(f32, f32)], side_bits: u8, margin: f32) -> faer::Mat<f32> {
    let src = tag_source_corners(side_bits, margin as f64);
    let dst: [(f64, f64); 4] = std::array::from_fn(|i| (corners[i].0 as f64, corners[i].1 as f64));
    match homography_4pt(&src, &dst) {
        Some(h) => faer::mat![
            [h[0] as f32, h[1] as f32, h[2] as f32],
            [h[3] as f32, h[4] as f32, h[5] as f32],
            [h[6] as f32, h[7] as f32, h[8] as f32],
        ],
        None => tag_affine(corners, side_bits, margin),
    }
}

pub fn tag_affine(corners: &[(f32, f32)], side_bits: u8, margin: f32) -> faer::Mat<f32> {
    let source = [
        (-margin, -margin),
        (-margin, side_bits as f32 - 1.0 + margin),
        (
            side_bits as f32 - 1.0 + margin,
            side_bits as f32 - 1.0 + margin,
        ),
        (side_bits as f32 - 1.0 + margin, -margin),
    ];

    let mut mat_a: faer::Mat<f32> = faer::Mat::zeros(8, 6);
    let mut mat_b: faer::Mat<f32> = faer::Mat::zeros(8, 1);

    for p in 0..4 {
        unsafe {
            *mat_a.get_mut_unchecked(p * 2, 0) = source[p].0;
            *mat_a.get_mut_unchecked(p * 2, 1) = source[p].1;
            *mat_a.get_mut_unchecked(p * 2, 2) = 1.0;
            *mat_a.get_mut_unchecked(p * 2 + 1, 3) = source[p].0;
            *mat_a.get_mut_unchecked(p * 2 + 1, 4) = source[p].1;
            *mat_a.get_mut_unchecked(p * 2 + 1, 5) = 1.0;
            *mat_b.get_mut_unchecked(p * 2, 0) = corners[p].0;
            *mat_b.get_mut_unchecked(p * 2 + 1, 0) = corners[p].1;
        }
    }
    mat_a
        .qr()
        .solve_lstsq_in_place_with_conj(faer::Conj::No, mat_b.as_mut());
    let h = mat_b.col(0);
    faer::mat![[h[0], h[1], h[2]], [h[3], h[4], h[5]], [0.0, 0.0, 1.0],]
}

pub fn hessian_response(img: &GrayImagef32) -> GrayImagef32 {
    let width = img.width() as usize;
    let height = img.height() as usize;
    let mut out = GrayImagef32::new(width as u32, height as u32);

    let img_slice = img.as_raw();
    let out_slice = out.as_mut();

    let img_ptr = img_slice.as_ptr();
    let out_ptr = out_slice.as_mut_ptr();

    for r in 1..height - 1 {
        let r_prev = (r - 1) * width;
        let r_curr = r * width;
        let r_next = (r + 1) * width;

        for c in 1..width - 1 {
            unsafe {
                let v11 = *img_ptr.add(r_prev + c - 1);
                let v12 = *img_ptr.add(r_prev + c);
                let v13 = *img_ptr.add(r_prev + c + 1);
                let v21 = *img_ptr.add(r_curr + c - 1);
                let v22 = *img_ptr.add(r_curr + c);
                let v23 = *img_ptr.add(r_curr + c + 1);
                let v31 = *img_ptr.add(r_next + c - 1);
                let v32 = *img_ptr.add(r_next + c);
                let v33 = *img_ptr.add(r_next + c + 1);

                let lxx = v21 - (v22 * 2.0) + v23;
                let lyy = v12 - (v22 * 2.0) + v32;
                let lxy = (v13 - v11 + v31 - v33) * 0.25;

                *out_ptr.add(r_curr + c) = lxx * lyy - lxy * lxy;
            }
        }
    }
    out
}
pub fn gaussian_blur_f32(img: &GrayImagef32, sigma: f32) -> GrayImagef32 {
    let radius = (sigma * 2.0).ceil() as i32;
    let size = (radius * 2 + 1) as usize;
    let mut kernel = vec![0.0f32; size];
    let two_sigma_sq = 2.0 * sigma * sigma;
    let mut sum = 0.0;
    for (i, val) in kernel.iter_mut().enumerate() {
        let x = (i as i32 - radius) as f32;
        let v = (-(x * x) / two_sigma_sq).exp();
        *val = v;
        sum += v;
    }
    for val in &mut kernel {
        *val /= sum;
    }

    let width = img.width() as usize;
    let height = img.height() as usize;
    let mut temp = GrayImagef32::new(width as u32, height as u32);
    let mut out = GrayImagef32::new(width as u32, height as u32);

    let img_raw = img.as_raw();
    let temp_raw = temp.as_mut();
    let out_raw = out.as_mut();

    let radius_u = radius as usize;

    // Horizontal pass
    for y in 0..height {
        let row_offset = y * width;
        let img_row = &img_raw[row_offset..row_offset + width];
        let temp_row = &mut temp_raw[row_offset..row_offset + width];

        // Left border
        for (x, temp_val) in temp_row.iter_mut().enumerate().take(radius_u.min(width)) {
            let mut val = 0.0;
            for (i, &kw) in kernel.iter().enumerate() {
                let kx = (x as i32 + i as i32 - radius).clamp(0, width as i32 - 1) as usize;
                unsafe {
                    val += *img_row.get_unchecked(kx) * kw;
                }
            }
            *temp_val = val;
        }

        // Center
        if width > 2 * radius_u {
            for (i, temp_val) in temp_row[radius_u..width - radius_u].iter_mut().enumerate() {
                let mut val = 0.0;
                let start_idx = i; // start_idx for img_row corresponds to the beginning of the kernel window
                for (k_idx, &kw) in kernel.iter().enumerate() {
                    unsafe {
                        val += *img_row.get_unchecked(start_idx + k_idx) * kw;
                    }
                }
                *temp_val = val;
            }
        }

        // Right border
        let right_start = width.saturating_sub(radius_u);
        for (i, temp_val) in temp_row[right_start..width].iter_mut().enumerate() {
            let x = i + right_start;
            if x < radius_u {
                continue;
            }
            let mut val = 0.0;
            for (k_idx, &kw) in kernel.iter().enumerate() {
                let kx = (x as i32 + k_idx as i32 - radius).clamp(0, width as i32 - 1) as usize;
                unsafe {
                    val += *img_row.get_unchecked(kx) * kw;
                }
            }
            *temp_val = val;
        }
    }

    // Vertical pass - Cache-friendly accumulation
    for y in 0..height {
        let out_row_offset = y * width;
        let out_row = &mut out_raw[out_row_offset..out_row_offset + width];

        for (i, &kw) in kernel.iter().enumerate() {
            let ky = (y as i32 + i as i32 - radius).clamp(0, height as i32 - 1) as usize;
            let temp_row_offset = ky * width;
            let temp_row = &temp_raw[temp_row_offset..temp_row_offset + width];

            for x in 0..width {
                unsafe {
                    *out_row.get_unchecked_mut(x) += *temp_row.get_unchecked(x) * kw;
                }
            }
        }
    }

    out
}

pub fn pixel_bfs(
    mat: &mut GrayImagef32,
    cluster: &mut Vec<(u32, u32)>,
    x: u32,
    y: u32,
    threshold: f32,
) {
    let mut stack = vec![(x, y)];
    while let Some((cx, cy)) = stack.pop() {
        if cx >= mat.width() || cy >= mat.height() {
            continue;
        }
        let v = unsafe { mat.unsafe_get_pixel(cx, cy).0[0] };
        if v < threshold {
            cluster.push((cx, cy));
            unsafe {
                mat.unsafe_put_pixel(cx, cy, [f32::MAX].into());
            }
            if cx > 0 {
                stack.push((cx - 1, cy));
            }
            stack.push((cx + 1, cy));
            if cy > 0 {
                stack.push((cx, cy - 1));
            }
            stack.push((cx, cy + 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn test_tag_homography() {
        // Simple case: identity mapping (with some scaling/translation)
        // corners: (0,0), (0,10), (10,10), (10,0)
        // side_bits: 10
        // margin: 0
        // source: (0,0), (0,9), (9,9), (9,0)
        // This should result in a homography that maps source to corners.
        // corners are roughly same as source but scaled by 10/9.
        let corners = [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)];
        let h = tag_homography(&corners, 10, 0.0);
        assert!(h.nrows() == 3);
        assert!(h.ncols() == 3);
        // We don't easily check values without applying it, but it shouldn't panic.
    }

    #[test]
    fn test_homography_4pt_reprojects_corners() {
        // Strong perspective quad at pixel scale.
        let src = tag_source_corners(10, 0.5);
        let dst = [
            (1012.3, 401.7),
            (1003.9, 655.2),
            (1391.4, 702.8),
            (1350.0, 380.1),
        ];
        let h = homography_4pt(&src, &dst).expect("non-degenerate quad");
        for (s, d) in src.iter().zip(dst.iter()) {
            let (u, v) = apply_homography(&h, s.0, s.1).unwrap();
            assert!(
                (u - d.0).abs() < 1e-6 && (v - d.1).abs() < 1e-6,
                "{u},{v} vs {d:?}"
            );
        }
    }

    #[test]
    fn test_homography_4pt_degenerate() {
        let src = tag_source_corners(10, 0.5);
        let collinear = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)];
        assert!(homography_4pt(&src, &collinear).is_none());
    }

    #[test]
    fn test_tag_affine() {
        let corners = [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)];
        let h = tag_affine(&corners, 10, 0.0);
        assert!(h.nrows() == 3);
        assert!(h.ncols() == 3);
        assert!((h[(2, 0)] - 0.0).abs() < 1e-6);
        assert!((h[(2, 1)] - 0.0).abs() < 1e-6);
        assert!((h[(2, 2)] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_hessian_response() {
        let mut img = GrayImagef32::new(5, 5);
        // Set center pixel high, neighbors low -> high curvature
        for y in 0..5 {
            for x in 0..5 {
                img.put_pixel(x, y, Luma([0.0]));
            }
        }
        img.put_pixel(2, 2, Luma([10.0]));

        // Hessian response should be non-zero around center
        let resp = hessian_response(&img);
        // Center (2,2) response depends on neighbors.
        // At (2,2): v22=10, others=0.
        // lxx = 0 - 20 + 0 = -20
        // lyy = 0 - 20 + 0 = -20
        // lxy = 0
        // det = 400
        // But the function iterates 1..h-1, 1..w-1.
        // So (2,2) is computed.
        let val = resp.get_pixel(2, 2)[0];
        assert!(val > 0.0);
    }

    #[test]
    fn test_pixel_bfs() {
        let mut img = GrayImagef32::new(5, 5);
        for y in 0..5 {
            for x in 0..5 {
                img.put_pixel(x, y, Luma([100.0]));
            }
        }
        // Create a dark region
        img.put_pixel(2, 2, Luma([10.0]));
        img.put_pixel(2, 3, Luma([10.0]));

        let mut cluster = Vec::new();
        pixel_bfs(&mut img, &mut cluster, 2, 2, 50.0);

        assert_eq!(cluster.len(), 2);
        assert!(cluster.contains(&(2, 2)));
        assert!(cluster.contains(&(2, 3)));

        // Visited pixels should be set to MAX
        assert_eq!(img.get_pixel(2, 2)[0], f32::MAX);
    }
}

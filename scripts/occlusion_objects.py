"""Procedural occlusion object renderer for upper head augmentation."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TYPES = ('book_roof', 'closed_notebook', 'cardboard_box', 'fabric_bag', 'cloth', 'wood_board')


def _rotate_pts(pts, angle_deg, cx, cy):
    rad = np.radians(angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    return [
        (cx + (x - cx) * cos_a - (y - cy) * sin_a, cy + (x - cx) * sin_a + (y - cy) * cos_a)
        for (x, y) in pts
    ]


def _build_geometry(object_type, cx, top_y, bw, bh, h_above, rng, heldout):
    faces, details = [], []

    if object_type == 'book_roof':
        w_half = bw * rng.uniform(0.54, 0.62)
        h_down = bh * rng.uniform(0.46, 0.53)
        sp_top = (cx, top_y - h_above)
        sp_mid = (cx, top_y + h_down * 0.34)
        lt = (cx - w_half * 0.94, top_y - h_above * 0.24)
        lb = (cx - w_half, top_y + h_down)
        rt = (cx + w_half * 0.94, top_y - h_above * 0.24)
        rb = (cx + w_half, top_y + h_down)

        pal = [
            ((248, 245, 236), (228, 224, 214), (115, 108, 98)),
            ((244, 238, 226), (222, 216, 202), (120, 110, 96)),
            ((240, 238, 232), (220, 216, 210), (105, 102, 95)),
        ] if not heldout else [
            ((236, 224, 202), (212, 198, 176), (118, 100, 78)),
            ((234, 230, 222), (210, 205, 196), (108, 102, 92)),
            ((228, 232, 236), (206, 212, 218), (96, 102, 110)),
        ]
        c_left, c_right, c_crease = pal[rng.randint(len(pal))]
        faces.extend([
            ([sp_top, lt, lb, sp_mid], c_left),
            ([sp_top, sp_mid, rb, rt], c_right),
        ])
        details.append(('line', [sp_top, sp_mid], c_crease, max(2, int(bw * 0.025))))
        stk_col = (195, 190, 180)
        details.append(('line', [(lt[0] + bw * 0.02, lt[1]), (lb[0] + bw * 0.02, lb[1])], stk_col, 1))
        details.append(('line', [(rt[0] - bw * 0.02, rt[1]), (rb[0] - bw * 0.02, rb[1])], stk_col, 1))
        print_col = (148, 142, 134)
        for t in (0.34, 0.46, 0.58, 0.70, 0.82):
            lo = (lt[0] * (1 - t) + lb[0] * t, lt[1] * (1 - t) + lb[1] * t)
            li = (sp_top[0] * (1 - t) + sp_mid[0] * t, sp_top[1] * (1 - t) + sp_mid[1] * t)
            details.append(('line', [
                (lo[0] + (li[0] - lo[0]) * 0.18, lo[1] + (li[1] - lo[1]) * 0.18),
                (lo[0] + (li[0] - lo[0]) * 0.82, lo[1] + (li[1] - lo[1]) * 0.82),
            ], print_col, 1))
            ro = (rt[0] * (1 - t) + rb[0] * t, rt[1] * (1 - t) + rb[1] * t)
            ri = (sp_top[0] * (1 - t) + sp_mid[0] * t, sp_top[1] * (1 - t) + sp_mid[1] * t)
            details.append(('line', [
                (ri[0] + (ro[0] - ri[0]) * 0.18, ri[1] + (ro[1] - ri[1]) * 0.18),
                (ri[0] + (ro[0] - ri[0]) * 0.82, ri[1] + (ro[1] - ri[1]) * 0.82),
            ], print_col, 1))

    elif object_type == 'closed_notebook':
        w_half = bw * rng.uniform(0.52, 0.58)
        h_down = bh * rng.uniform(0.42, 0.48)
        cov_edge = max(2.0, bh * 0.055)
        pw = max(2.0, bw * 0.05)
        p1 = (cx - w_half, top_y - h_above)
        p2 = (cx + w_half * 0.88, top_y - h_above * 0.85)
        p3 = (cx + w_half * 0.88, top_y + h_down - cov_edge)
        p4 = (cx - w_half, top_y + h_down - cov_edge)
        p_edge_b = [p4, p3, (p3[0], p3[1] + cov_edge), (p4[0], p4[1] + cov_edge)]
        p_edge_r = [(p2[0] - pw, p2[1]), p2, p3, (p3[0] - pw, p3[1])]
        sp_w = bw * 0.08
        s_top = (p1[0] + sp_w, p1[1] + (p2[1] - p1[1]) * 0.05)
        s_bot = (p4[0] + sp_w, p4[1] + (p3[1] - p4[1]) * 0.05)
        spine_poly = [p1, s_top, s_bot, p4]

        pal = [
            ((32, 48, 78), (22, 34, 56), (185, 145, 75)),
            ((42, 46, 52), (28, 32, 36), (165, 55, 48)),
            ((34, 62, 46), (24, 44, 32), (195, 160, 80)),
            ((92, 36, 42), (66, 24, 28), (205, 175, 95)),
        ] if not heldout else [
            ((145, 85, 45), (105, 60, 30), (65, 38, 22)),
            ((75, 42, 78), (52, 28, 55), (195, 165, 90)),
            ((38, 86, 92), (26, 60, 65), (210, 175, 90)),
        ]
        c_cov, c_sp, c_acc = pal[rng.randint(len(pal))]
        faces.extend([
            ([p1, p2, p3, p4], c_cov),
            (p_edge_b, (242, 238, 225)),
            (p_edge_r, (235, 230, 218)),
            (spine_poly, c_sp),
        ])
        details.append(('line', [s_top, s_bot], (20, 24, 30), max(1, int(bw * 0.02))))
        details.append(('line', [(p4[0], p4[1] + cov_edge * 0.35), (p3[0], p3[1] + cov_edge * 0.35)], (188, 182, 170), 1))
        details.append(('line', [(p4[0], p4[1] + cov_edge * 0.70), (p3[0], p3[1] + cov_edge * 0.70)], (175, 168, 156), 1))
        details.append(('line', [(p2[0] - pw * 0.5, p2[1]), (p3[0] - pw * 0.5, p3[1])], (182, 176, 164), 1))
        bx_pos = cx + w_half * 0.48
        b_top = (bx_pos, p1[1] + (p2[1] - p1[1]) * 0.75)
        b_bot = (bx_pos, p4[1] + (p3[1] - p4[1]) * 0.75)
        details.append(('line', [b_top, b_bot], c_acc, max(2, int(bw * 0.035))))

    elif object_type == 'cardboard_box':
        w_half = bw * rng.uniform(0.50, 0.58)
        h_down = bh * rng.uniform(0.42, 0.48)
        f_top = top_y - h_above * 0.28
        top_face = [(cx - w_half * 0.85, f_top), (cx - w_half * 0.65, top_y - h_above), (cx + w_half * 0.65, top_y - h_above), (cx + w_half * 0.85, f_top)]
        front_face = [(cx - w_half * 0.85, f_top), (cx + w_half * 0.85, f_top), (cx + w_half * 0.85, top_y + h_down), (cx - w_half * 0.85, top_y + h_down)]
        tw = max(2.5, bw * 0.06)
        tape_top = [(cx - tw, top_y - h_above), (cx + tw, top_y - h_above), (cx + tw, f_top), (cx - tw, f_top)]
        tape_front = [(cx - tw, f_top), (cx + tw, f_top), (cx + tw, top_y + h_down), (cx - tw, top_y + h_down)]

        pal = [
            ((192, 158, 112), (168, 132, 90), (200, 165, 95)),
            ((178, 142, 98), (152, 118, 78), (185, 148, 88)),
            ((206, 174, 124), (182, 146, 100), (212, 176, 105)),
        ] if not heldout else [
            ((158, 148, 134), (134, 124, 112), (165, 138, 98)),
            ((150, 114, 76), (126, 94, 60), (162, 126, 74)),
            ((216, 188, 144), (192, 162, 120), (202, 158, 92)),
        ]
        c_top, c_front, c_tape = pal[rng.randint(len(pal))]
        faces.extend([
            (top_face, c_top),
            (front_face, c_front),
            (tape_top, c_tape),
            (tape_front, c_tape),
        ])
        c_crease = (int(c_front[0] * 0.75), int(c_front[1] * 0.75), int(c_front[2] * 0.75))
        details.append(('line', [(cx - w_half * 0.85, f_top), (cx + w_half * 0.85, f_top)], c_crease, max(1, int(bw * 0.02))))
        details.append(('line', [(cx, top_y - h_above), (cx, f_top)], c_crease, 1))
        c_th = (min(255, c_tape[0] + 30), min(255, c_tape[1] + 30), min(255, c_tape[2] + 25))
        details.append(('line', [(cx - tw, f_top), (cx - tw, top_y + h_down)], c_th, 1))
        details.append(('line', [(cx + tw, f_top), (cx + tw, top_y + h_down)], c_th, 1))
        details.append(('line', [(cx - w_half * 0.80, top_y + h_down * 0.35), (cx + w_half * 0.80, top_y + h_down * 0.35)], c_crease, 1))
        details.append(('line', [(cx - w_half * 0.80, top_y + h_down * 0.70), (cx + w_half * 0.80, top_y + h_down * 0.70)], c_crease, 1))

    elif object_type == 'cloth':
        w_half = bw * rng.uniform(0.52, 0.60)
        h_down = bh * rng.uniform(0.44, 0.50)
        p_tl = (cx - w_half, top_y - h_above * 0.35)
        p_t1 = (cx - w_half * 0.52, top_y - h_above * 0.75)
        p_tc = (cx, top_y - h_above * 0.90)
        p_t2 = (cx + w_half * 0.52, top_y - h_above * 0.75)
        p_tr = (cx + w_half, top_y - h_above * 0.35)
        p_br = (cx + w_half * 0.95, top_y + h_down * 0.88)
        p_b2 = (cx + w_half * 0.50, top_y + h_down * 0.98)
        p_bc = (cx, top_y + h_down * 0.84)
        p_b1 = (cx - w_half * 0.50, top_y + h_down * 0.98)
        p_bl = (cx - w_half * 0.95, top_y + h_down * 0.88)
        cloth_poly = [p_tl, p_t1, p_tc, p_t2, p_tr, p_br, p_b2, p_bc, p_b1, p_bl]

        pal = [
            ((160, 50, 50), (115, 34, 34), (192, 80, 80), (132, 40, 40)),
            ((46, 74, 118), (30, 50, 84), (74, 106, 154), (36, 60, 98)),
            ((70, 98, 75), (48, 72, 52), (95, 128, 100), (56, 82, 62)),
            ((64, 66, 72), (44, 46, 50), (90, 92, 98), (52, 54, 58)),
        ] if not heldout else [
            ((192, 135, 46), (145, 100, 30), (222, 168, 72), (162, 112, 36)),
            ((112, 56, 115), (80, 36, 82), (145, 82, 148), (92, 44, 95)),
            ((172, 82, 60), (128, 58, 40), (202, 112, 85), (142, 66, 46)),
        ]
        c_main, c_shd, c_hl, c_seam = pal[rng.randint(len(pal))]
        faces.append((cloth_poly, c_main))
        details.append(('line', [(cx - w_half * 0.28, top_y - h_above * 0.55), (cx - w_half * 0.45, top_y + h_down * 0.20), (cx - w_half * 0.50, top_y + h_down * 0.90)], c_shd, 2))
        details.append(('line', [(cx - w_half * 0.25, top_y - h_above * 0.55), (cx - w_half * 0.42, top_y + h_down * 0.20), (cx - w_half * 0.47, top_y + h_down * 0.90)], c_hl, 1))
        details.append(('line', [(cx + w_half * 0.28, top_y - h_above * 0.55), (cx + w_half * 0.45, top_y + h_down * 0.20), (cx + w_half * 0.50, top_y + h_down * 0.90)], c_shd, 2))
        details.append(('line', [(cx + w_half * 0.31, top_y - h_above * 0.55), (cx + w_half * 0.48, top_y + h_down * 0.20), (cx + w_half * 0.53, top_y + h_down * 0.90)], c_hl, 1))
        details.append(('line', [(cx, top_y - h_above * 0.40), (cx, top_y + h_down * 0.78)], c_shd, 2))
        details.append(('line', [(cx + bw * 0.02, top_y - h_above * 0.40), (cx + bw * 0.02, top_y + h_down * 0.78)], c_hl, 1))
        details.append(('line', [
            (p_bl[0] + bw * 0.02, p_bl[1] - bh * 0.02),
            (p_b1[0], p_b1[1] - bh * 0.03),
            (p_bc[0], p_bc[1] - bh * 0.03),
            (p_b2[0], p_b2[1] - bh * 0.03),
            (p_br[0] - bw * 0.02, p_br[1] - bh * 0.02),
        ], c_seam, 1))

    elif object_type == 'fabric_bag':
        w_half = bw * rng.uniform(0.52, 0.58)
        h_down = bh * rng.uniform(0.42, 0.48)
        p_tl = (cx - w_half * 0.78, top_y - h_above * 0.16)
        p_tr = (cx + w_half * 0.78, top_y - h_above * 0.16)
        p_br = (cx + w_half * 0.84, top_y + h_down * 0.94)
        p_b_rb = (cx + w_half * 0.74, top_y + h_down)
        p_b_lb = (cx - w_half * 0.74, top_y + h_down)
        p_bl = (cx - w_half * 0.84, top_y + h_down * 0.94)
        bag_poly = [p_tl, p_tr, p_br, p_b_rb, p_b_lb, p_bl]

        rim_poly = [p_tl, p_tr, (p_tr[0], p_tr[1] + bh * 0.04), (p_tl[0], p_tl[1] + bh * 0.04)]

        hw = bw * 0.08
        hl1 = [(cx - w_half * 0.45, top_y - h_above * 0.16), (cx - w_half * 0.40, top_y - h_above), (cx - w_half * 0.40 + hw, top_y - h_above), (cx - w_half * 0.45 + hw, top_y - h_above * 0.16)]
        hl2 = [(cx - w_half * 0.25 - hw, top_y - h_above * 0.16), (cx - w_half * 0.25 - hw, top_y - h_above), (cx - w_half * 0.25, top_y - h_above), (cx - w_half * 0.25, top_y - h_above * 0.16)]
        hl_bar = [(cx - w_half * 0.40, top_y - h_above), (cx - w_half * 0.25, top_y - h_above), (cx - w_half * 0.25, top_y - h_above + bh * 0.04), (cx - w_half * 0.40, top_y - h_above + bh * 0.04)]

        hr1 = [(cx + w_half * 0.25, top_y - h_above * 0.16), (cx + w_half * 0.25, top_y - h_above), (cx + w_half * 0.25 + hw, top_y - h_above), (cx + w_half * 0.25 + hw, top_y - h_above * 0.16)]
        hr2 = [(cx + w_half * 0.45 - hw, top_y - h_above * 0.16), (cx + w_half * 0.45 - hw, top_y - h_above), (cx + w_half * 0.45, top_y - h_above), (cx + w_half * 0.45, top_y - h_above * 0.16)]
        hr_bar = [(cx + w_half * 0.25, top_y - h_above), (cx + w_half * 0.45, top_y - h_above), (cx + w_half * 0.45, top_y - h_above + bh * 0.04), (cx + w_half * 0.25, top_y - h_above + bh * 0.04)]

        pal = [
            ((225, 216, 196), (182, 170, 146), (160, 148, 126)),
            ((68, 86, 116), (46, 62, 88), (38, 50, 72)),
            ((88, 98, 72), (64, 74, 52), (52, 60, 42)),
        ] if not heldout else [
            ((180, 84, 68), (140, 60, 46), (115, 48, 38)),
            ((204, 168, 70), (162, 130, 48), (135, 105, 36)),
            ((64, 116, 110), (46, 90, 84), (38, 74, 68)),
        ]
        c_bag, c_h, c_seam = pal[rng.randint(len(pal))]
        faces.extend([
            (hl1, c_h), (hl2, c_h), (hl_bar, c_h),
            (hr1, c_h), (hr2, c_h), (hr_bar, c_h),
            (bag_poly, c_bag),
            (rim_poly, c_h),
        ])
        details.append(('line', [(p_tl[0], p_tl[1] + bh * 0.04), (p_tr[0], p_tr[1] + bh * 0.04)], c_seam, 1))
        details.append(('line', [(p_tl[0] + bw * 0.03, p_tl[1] + bh * 0.04), (p_bl[0] + bw * 0.03, p_bl[1])], c_seam, 1))
        details.append(('line', [(p_tr[0] - bw * 0.03, p_tr[1] + bh * 0.04), (p_br[0] - bw * 0.03, p_br[1])], c_seam, 1))
        details.append(('line', [(cx - w_half * 0.43, p_tl[1] + bh * 0.005), (cx - w_half * 0.27, p_tl[1] + bh * 0.035)], c_seam, 1))
        details.append(('line', [(cx - w_half * 0.43, p_tl[1] + bh * 0.035), (cx - w_half * 0.27, p_tl[1] + bh * 0.005)], c_seam, 1))
        details.append(('line', [(cx + w_half * 0.27, p_tr[1] + bh * 0.005), (cx + w_half * 0.43, p_tr[1] + bh * 0.035)], c_seam, 1))
        details.append(('line', [(cx + w_half * 0.27, p_tr[1] + bh * 0.035), (cx + w_half * 0.43, p_tr[1] + bh * 0.005)], c_seam, 1))
        c_shd = (int(c_bag[0] * 0.8), int(c_bag[1] * 0.8), int(c_bag[2] * 0.8))
        details.append(('line', [(cx - w_half * 0.22, top_y + bh * 0.05), (cx - w_half * 0.30, top_y + h_down * 0.85)], c_shd, 2))
        details.append(('line', [(cx + w_half * 0.22, top_y + bh * 0.05), (cx + w_half * 0.30, top_y + h_down * 0.85)], c_shd, 2))
        details.append(('line', [(cx, top_y + bh * 0.08), (cx, top_y + h_down * 0.90)], c_shd, 1))

    elif object_type == 'wood_board':
        w_half = bw * rng.uniform(0.52, 0.58)
        h_down = bh * rng.uniform(0.42, 0.48)
        p1 = (cx - w_half, top_y - h_above * 0.55)
        p2 = (cx + w_half * 0.82, top_y - h_above * 0.35)
        p3 = (cx + w_half * 0.82, top_y + h_down * 0.82)
        p4 = (cx - w_half, top_y + h_down)
        end_dx = max(3.0, bw * 0.09)
        end_dy = max(2.0, bh * 0.035)
        end_face = [p2, (p2[0] + end_dx, p2[1] + end_dy), (p3[0] + end_dx, p3[1] + end_dy), p3]

        pal = [
            ((186, 138, 88), (142, 98, 58), (148, 104, 62), (92, 58, 30), (122, 82, 46)),
            ((172, 116, 76), (128, 80, 50), (134, 86, 52), (82, 48, 28), (112, 68, 40)),
            ((202, 156, 106), (156, 112, 70), (164, 118, 74), (105, 70, 38), (138, 96, 56)),
        ] if not heldout else [
            ((106, 72, 52), (74, 48, 32), (80, 52, 36), (48, 28, 18), (66, 42, 28)),
            ((142, 136, 126), (106, 100, 92), (114, 108, 100), (74, 70, 64), (95, 90, 84)),
            ((166, 96, 68), (122, 68, 46), (130, 72, 50), (80, 40, 26), (108, 56, 38)),
        ]
        c_face, c_end, c_grain, c_kcore, c_kring = pal[rng.randint(len(pal))]
        faces.extend([
            ([p1, p2, p3, p4], c_face),
            (end_face, c_end),
        ])
        ku = rng.uniform(0.35, 0.65)
        kv = rng.uniform(0.32, 0.68)
        kl = (p1[0] * (1 - kv) + p4[0] * kv, p1[1] * (1 - kv) + p4[1] * kv)
        kr = (p2[0] * (1 - kv) + p3[0] * kv, p2[1] * (1 - kv) + p3[1] * kv)
        kx = kl[0] * (1 - ku) + kr[0] * ku
        ky = kl[1] * (1 - ku) + kr[1] * ku
        kr_rad = max(2.0, min(bw, bh) * 0.04)
        knot_pts = [
            (kx + kr_rad * 1.3 * np.cos(a), ky + kr_rad * 0.8 * np.sin(a))
            for a in np.linspace(0, 2 * np.pi, 9)[:-1]
        ]
        faces.append((knot_pts, c_kcore))
        knot_ring = [
            (kx + kr_rad * 2.2 * np.cos(a), ky + kr_rad * 1.4 * np.sin(a))
            for a in np.linspace(0, 2 * np.pi, 13)
        ]
        details.append(('line', knot_ring, c_kring, 1))

        for i in range(6):
            v_frac = 0.10 + 0.15 * i + rng.uniform(-0.02, 0.02)
            g_start = (p1[0] * (1 - v_frac) + p4[0] * v_frac, p1[1] * (1 - v_frac) + p4[1] * v_frac)
            g_end = (p2[0] * (1 - v_frac) + p3[0] * v_frac, p2[1] * (1 - v_frac) + p3[1] * v_frac)
            grain_pts = []
            for u in (0.0, 0.25, 0.50, 0.75, 1.0):
                px = g_start[0] * (1 - u) + g_end[0] * u
                py = g_start[1] * (1 - u) + g_end[1] * u
                wave = np.sin(u * np.pi * 3.0 + i) * (bh * 0.015)
                d_knot = np.hypot(px - kx, py - ky)
                if d_knot < kr_rad * 3.2:
                    sgn = 1.0 if py >= ky else -1.0
                    py += sgn * (1.0 - d_knot / (kr_rad * 3.2)) * kr_rad * 1.6
                grain_pts.append((px, py + wave))
            details.append(('line', grain_pts, c_grain, 1))

        details.append(('line', [(p2[0] + end_dx * 0.3, p2[1] + end_dy * 0.3), (p3[0] + end_dx * 0.3, p3[1] + end_dy * 0.3)], c_face, 1))
        details.append(('line', [(p2[0] + end_dx * 0.7, p2[1] + end_dy * 0.7), (p3[0] + end_dx * 0.7, p3[1] + end_dy * 0.7)], c_face, 1))

    return faces, details


def render_occlusion(image, bbox, other_boxes, object_type, seed, heldout=False):
    if object_type not in TYPES:
        return None

    if bbox is None or len(bbox) != 4:
        return None
    if not all(np.isfinite(v) for v in bbox):
        return None

    W, H = image.size
    bx, by, bw, bh = (float(v) for v in bbox)
    if bw < 28 or bh < 28:
        return None

    # Target head bounding box must be positive, in-image, and leave border 12 on sides
    if bx < 12.0 or (bx + bw) > (W - 12.0) or by < 0.0 or (by + bh) > float(H):
        return None

    cx = bx + bw * 0.5
    top_y = by
    avail_above = top_y

    rng = np.random.RandomState(seed)

    # Propose above-head height and safely clip or reject placement BEFORE geometry
    if object_type == 'book_roof':
        if avail_above < bh * 0.40:
            return None
        h_above = bh * (rng.uniform(0.55, 0.78) if not heldout else rng.uniform(0.62, 0.86))
        if h_above > avail_above - 10.0:
            h_above = avail_above - 10.0
        if h_above < bh * 0.40:
            return None
    else:
        if avail_above < bh * 0.18:
            return None
        h_above = bh * (rng.uniform(0.24, 0.34) if not heldout else rng.uniform(0.28, 0.38))
        if h_above > avail_above - 6.0:
            h_above = max(bh * 0.16, avail_above - 6.0)

    angle = rng.uniform(-6.0, 6.0) if not heldout else float(rng.choice([-1.0, 1.0])) * rng.uniform(8.0, 13.0)

    faces, details = _build_geometry(object_type, cx, top_y, bw, bh, h_above, rng, heldout)
    rot_faces = [(_rotate_pts(pts, angle, cx, top_y), col) for pts, col in faces]
    rot_details = [(kind, _rotate_pts(pts, angle, cx, top_y), col, w) for kind, pts, col, w in details]

    # Validate raw rotated vertices BEFORE rasterization: silhouette sideborder 12, top/bottom uncut
    raw_pts = []
    for pts, _ in rot_faces:
        raw_pts.extend(pts)
    for _, pts, _, _ in rot_details:
        raw_pts.extend(pts)

    for vx, vy in raw_pts:
        if not (np.isfinite(vx) and np.isfinite(vy)):
            return None
        if vx < 12.0 or vx > (W - 12.0) or vy < 0.0 or vy > (H - 1.0):
            return None

    # Rasterize mainmask core and object layers
    core_img = Image.new('L', (W, H), 0)
    core_draw = ImageDraw.Draw(core_img)
    obj_img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    obj_draw = ImageDraw.Draw(obj_img)

    for pts, col in rot_faces:
        core_draw.polygon(pts, fill=255)
        obj_draw.polygon(pts, fill=col + (255,))

    for kind, pts, col, w in rot_details:
        if kind == 'line':
            core_draw.line(pts, fill=255, width=w)
            obj_draw.line(pts, fill=col + (255,), width=w)

    core_np = np.array(core_img)
    mask_pts = np.argwhere(core_np >= 128)
    if len(mask_pts) == 0:
        return None

    min_y, min_x = mask_pts.min(axis=0)
    max_y, max_x = mask_pts.max(axis=0)

    # Reject if rasterized silhouette clips side margins or top/bottom
    if min_x < 12 or max_x >= W - 12 or min_y < 0 or max_y >= H:
        return None

    # Coverage on target head
    x1 = max(0, int(np.floor(bx)))
    y1 = max(0, int(np.floor(by)))
    x2 = min(W, int(np.ceil(bx + bw)))
    y2 = min(H, int(np.ceil(by + bh)))
    if x2 <= x1 or y2 <= y1:
        return None

    head_area = max(1.0, float((x2 - x1) * (y2 - y1)))
    overlap_cnt = int(np.count_nonzero(core_np[y1:y2, x1:x2] >= 128))
    head_coverage = overlap_cnt / head_area

    if not (0.30 <= head_coverage <= 0.60):
        return None

    # Lower head/face must stay visible
    lower_y = int(np.floor(by + 0.65 * bh))
    if lower_y < y2 and np.count_nonzero(core_np[lower_y:y2, x1:x2] >= 128) > 0.05 * head_area:
        return None

    # Check overlaps with any other head
    max_other_cov = 0.0
    for obx, oby, obw, obh in other_boxes:
        ox1 = max(0, int(np.floor(obx)))
        oy1 = max(0, int(np.floor(oby)))
        ox2 = min(W, int(np.ceil(obx + obw)))
        oy2 = min(H, int(np.ceil(oby + obh)))
        if ox2 > ox1 and oy2 > oy1:
            o_area = max(1.0, float((ox2 - ox1) * (oy2 - oy1)))
            o_overlap = int(np.count_nonzero(core_np[oy1:oy2, ox1:ox2] >= 128))
            cov = o_overlap / o_area
            if cov > max_other_cov:
                max_other_cov = cov
            if cov > 0.15:
                return None

    # Procedural grain constrained strictly to silhouette
    obj_np = np.array(obj_img)
    grain = rng.randint(-12, 13, size=(H, W, 3), dtype=np.int16)
    rgb = np.clip(obj_np[..., :3].astype(np.int16) + grain, 0, 255).astype(np.uint8)
    obj_np[..., :3] = rgb
    obj_np[..., 3] = core_np
    obj_textured = Image.fromarray(obj_np, mode='RGBA')

    # Subtle Gaussian blurred shadow
    s_mask = Image.new('L', (W, H), 0)
    s_dx = int(bw * 0.02 * (1.0 if angle >= 0 else -1.0))
    s_dy = int(max(2.0, bh * 0.05))
    s_mask.paste(core_img, (s_dx, s_dy))
    s_blur = s_mask.filter(ImageFilter.GaussianBlur(radius=int(max(2.0, round(bh * 0.05)))))
    shadow_np = np.zeros((H, W, 4), dtype=np.uint8)
    shadow_np[..., 0:3] = 20
    shadow_np[..., 3] = (np.array(s_blur).astype(np.float32) * 0.35).astype(np.uint8)
    shadow_img = Image.fromarray(shadow_np, mode='RGBA')

    # Composite layers onto a clean copy; original input must never be mutated
    orig_bytes = image.tobytes() if hasattr(image, 'tobytes') else None
    out_img = image.copy()
    if out_img.mode != 'RGB':
        out_img = out_img.convert('RGB')
    out_img.paste(shadow_img, (0, 0), shadow_img)
    out_img.paste(obj_textured, (0, 0), obj_textured)

    if orig_bytes is not None and hasattr(image, 'tobytes'):
        if image.tobytes() != orig_bytes:
            return None

    metadata = {
        'object_type': str(object_type),
        'seed': int(seed),
        'head_coverage': float(round(head_coverage, 4)),
        'other_head_max_coverage': float(round(max_other_cov, 4)),
        'synthetic': True,
        'heldout': bool(heldout),
        'mask_bbox': [int(min_x), int(min_y), int(max_x), int(max_y)],
        'notes': f"{object_type} procedural overlay",
    }

    return out_img, metadata


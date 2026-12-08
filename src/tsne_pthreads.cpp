#include <cstdio>
#include <chrono>
#include <cmath>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <functional>

extern "C" {
#include "../starter/data.h"
}

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static int get_num_threads() {
    const char *env_p = std::getenv("PTHREAD_NUM_THREADS");
    if (!env_p || !*env_p) env_p = std::getenv("OMP_NUM_THREADS");
    int t = (env_p && *env_p) ? std::atoi(env_p) : 2;
    return (t > 0) ? t : 1;
}

struct RangeTaskArgs {
    int64_t begin;
    int64_t end;
    int tid;
    int nthreads;
    const std::function<void(int64_t, int64_t, int)> *fn;
};

static void *range_worker(void *raw) {
    auto *args = static_cast<RangeTaskArgs *>(raw);
    int64_t total = args->end - args->begin;
    if (total <= 0) return nullptr;

    int active = (total < args->nthreads) ? static_cast<int>(total) : args->nthreads;
    if (args->tid >= active) return nullptr;

    int64_t chunk = total / active;
    int64_t rem = total % active;
    int64_t s = args->begin + args->tid * chunk + (args->tid < rem ? args->tid : rem);
    int64_t e = s + chunk + (args->tid < rem ? 1 : 0);

    (*args->fn)(s, e, args->tid);
    return nullptr;
}

static void parallel_for_range(int64_t begin, int64_t end, int nthreads,
                               const std::function<void(int64_t, int64_t, int)> &fn) {
    if (end <= begin) return;
    if (nthreads <= 1 || (end - begin) == 1) {
        fn(begin, end, 0);
        return;
    }

    std::vector<pthread_t> threads(static_cast<size_t>(nthreads));
    std::vector<RangeTaskArgs> args(static_cast<size_t>(nthreads));

    for (int t = 0; t < nthreads; t++) {
        args[static_cast<size_t>(t)] = RangeTaskArgs{begin, end, t, nthreads, &fn};
        pthread_create(&threads[static_cast<size_t>(t)], nullptr, range_worker, &args[static_cast<size_t>(t)]);
    }
    for (int t = 0; t < nthreads; t++) {
        pthread_join(threads[static_cast<size_t>(t)], nullptr);
    }
}

static double entropy_row(const graph_t &W, int64_t i, double beta) {
    double wmax = 0.0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        if (W.val[k] > wmax) wmax = W.val[k];
    }
    if (wmax <= 0.0) return 0.0;

    double s = 0.0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        s += std::pow(W.val[k] / wmax, beta);
    }

    double H = 0.0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        double p = std::pow(W.val[k] / wmax, beta) / s;
        if (p > 0.0) H -= p * std::log(p);
    }
    return H;
}

static double find_beta(const graph_t &W, int64_t i, double u) {
    int64_t d = W.colptr[i + 1] - W.colptr[i];
    if (u >= static_cast<double>(d)) return 0.0;

    double wmin = W.val[W.colptr[i]];
    double wmax = wmin;
    for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        if (W.val[k] > wmax) wmax = W.val[k];
        if (W.val[k] < wmin) wmin = W.val[k];
    }
    if (wmax == wmin) return 0.0;

    double target = std::log(static_cast<double>(u < d ? u : d));
    double lo = 0.0, hi = 1.0;
    int count = 0;
    while (entropy_row(W, i, hi) > target && count < 100) {
        hi *= 2.0;
        count++;
    }

    double beta = 0.0;
    for (int steps = 0; steps < 100; steps++) {
        beta = 0.5 * (lo + hi);
        double H = entropy_row(W, i, beta);
        if (std::fabs(H - target) < 1e-5) break;
        if (H > target) lo = beta;
        else hi = beta;
    }
    return beta;
}

static void row_probs(const graph_t &W, int64_t i, double beta, std::vector<double> &pc) {
    double wmax = 0.0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        if (W.val[k] > wmax) wmax = W.val[k];
    }
    double sum = 0.0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        double v = (wmax > 0.0) ? std::pow(W.val[k] / wmax, beta) : 0.0;
        pc[k] = v;
        sum += v;
    }
    if (sum > 0.0) {
        for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
            pc[k] /= sum;
        }
    }
}

static int64_t find_pos(const graph_t &W, int64_t col, int64_t row) {
    int64_t lo = W.colptr[col];
    int64_t hi = W.colptr[col + 1] - 1;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (W.row[mid] == row) return mid;
        if (W.row[mid] < row) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static void attraction(const graph_t &W, const std::vector<double> &P,
                       const double *Y, std::vector<double> &Fattr, int nthreads) {
    parallel_for_range(0, W.n, nthreads, [&](int64_t s, int64_t e, int) {
        for (int64_t i = s; i < e; i++) {
            double fx = 0.0, fy = 0.0;
            for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
                int64_t j = W.row[k];
                double dx = Y[2 * i] - Y[2 * j];
                double dy = Y[2 * i + 1] - Y[2 * j + 1];
                double d2 = dx * dx + dy * dy;
                double q = P[k] / (1.0 + d2);
                fx += q * dx;
                fy += q * dy;
            }
            Fattr[2 * i] = fx;
            Fattr[2 * i + 1] = fy;
        }
    });
}

static double leaf_indices(int64_t n, const double *Y, int L, std::vector<int64_t> &leaf) {
    double xmin = Y[0], xmax = xmin;
    double ymin = Y[1], ymax = ymin;
    for (int64_t i = 0; i < n; i++) {
        double x = Y[2 * i], y = Y[2 * i + 1];
        if (x > xmax) xmax = x;
        if (x < xmin) xmin = x;
        if (y > ymax) ymax = y;
        if (y < ymin) ymin = y;
    }

    double wx = xmax - xmin;
    double wy = ymax - ymin;
    double side = (wy > wx) ? wy : wx;
    if (side <= 0.0) side = 1.0;

    int64_t m = static_cast<int64_t>(1) << L;
    for (int64_t i = 0; i < n; i++) {
        int64_t cx = static_cast<int64_t>((Y[2 * i] - xmin) / side * m);
        int64_t cy = static_cast<int64_t>((Y[2 * i + 1] - ymin) / side * m);
        if (cx > m - 1) cx = m - 1;
        if (cx < 0) cx = 0;
        if (cy > m - 1) cy = m - 1;
        if (cy < 0) cy = 0;
        leaf[i] = cy * m + cx;
    }
    return side;
}

static void counting_sort(int64_t n, int64_t nleaves,
                          const std::vector<int64_t> &leaf,
                          std::vector<int64_t> &start,
                          std::vector<int64_t> &order) {
    start.assign(static_cast<size_t>(nleaves + 1), 0);
    order.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        start[static_cast<size_t>(leaf[i] + 1)]++;
    }
    for (int64_t c = 0; c < nleaves; c++) {
        start[static_cast<size_t>(c + 1)] += start[static_cast<size_t>(c)];
    }
    std::vector<int64_t> pos(start);
    for (int64_t i = 0; i < n; i++) {
        order[static_cast<size_t>(pos[static_cast<size_t>(leaf[i])]++)] = i;
    }
}

static void centers_of_mass(int64_t n, const double *Y, int L,
                            const std::vector<int64_t> &start,
                            const std::vector<int64_t> &order,
                            std::vector<std::vector<int64_t>> &cnt,
                            std::vector<std::vector<double>> &sx,
                            std::vector<std::vector<double>> &sy,
                            int nthreads) {
    cnt.assign(static_cast<size_t>(L + 1), {});
    sx.assign(static_cast<size_t>(L + 1), {});
    sy.assign(static_cast<size_t>(L + 1), {});

    for (int l = 0; l <= L; l++) {
        int64_t cells = static_cast<int64_t>(1) << (2 * l);
        cnt[static_cast<size_t>(l)].assign(static_cast<size_t>(cells), 0);
        sx[static_cast<size_t>(l)].assign(static_cast<size_t>(cells), 0.0);
        sy[static_cast<size_t>(l)].assign(static_cast<size_t>(cells), 0.0);
    }

    int64_t leaves = static_cast<int64_t>(1) << (2 * L);
    parallel_for_range(0, leaves, nthreads, [&](int64_t s, int64_t e, int) {
        for (int64_t c = s; c < e; c++) {
            int64_t lc = 0;
            double lsx = 0.0, lsy = 0.0;
            for (int64_t t = start[static_cast<size_t>(c)]; t < start[static_cast<size_t>(c + 1)]; t++) {
                int64_t i = order[static_cast<size_t>(t)];
                lc += 1;
                lsx += Y[2 * i];
                lsy += Y[2 * i + 1];
            }
            cnt[static_cast<size_t>(L)][static_cast<size_t>(c)] = lc;
            sx[static_cast<size_t>(L)][static_cast<size_t>(c)] = lsx;
            sy[static_cast<size_t>(L)][static_cast<size_t>(c)] = lsy;
        }
    });

    for (int l = L - 1; l >= 0; l--) {
        int64_t m = static_cast<int64_t>(1) << l;
        int64_t total_cells = m * m;
        parallel_for_range(0, total_cells, nthreads, [&](int64_t s, int64_t e, int) {
            for (int64_t g = s; g < e; g++) {
                int64_t cy = g / m;
                int64_t cx = g % m;
                int64_t mc = 2 * m;
                int64_t csum = 0;
                double xsum = 0.0, ysum = 0.0;
                for (int64_t dy = 0; dy < 2; dy++) {
                    for (int64_t dx = 0; dx < 2; dx++) {
                        int64_t child = (2 * cy + dy) * mc + (2 * cx + dx);
                        csum += cnt[static_cast<size_t>(l + 1)][static_cast<size_t>(child)];
                        xsum += sx[static_cast<size_t>(l + 1)][static_cast<size_t>(child)];
                        ysum += sy[static_cast<size_t>(l + 1)][static_cast<size_t>(child)];
                    }
                }
                cnt[static_cast<size_t>(l)][static_cast<size_t>(g)] = csum;
                sx[static_cast<size_t>(l)][static_cast<size_t>(g)] = xsum;
                sy[static_cast<size_t>(l)][static_cast<size_t>(g)] = ysum;
            }
        });
    }
}

static double repulsion_bh(int64_t n, const double *Y, int L, double side, double theta,
                           const std::vector<int64_t> &start,
                           const std::vector<int64_t> &order,
                           const std::vector<std::vector<int64_t>> &cnt,
                           const std::vector<std::vector<double>> &sx,
                           const std::vector<std::vector<double>> &sy,
                           std::vector<double> &Frep,
                           int nthreads) {
    std::vector<double> r_level(static_cast<size_t>(L + 1));
    for (int l = 0; l <= L; l++) {
        double side_l = side / static_cast<double>(static_cast<int64_t>(1) << l);
        r_level[static_cast<size_t>(l)] = side_l * std::sqrt(2.0);
    }

    std::vector<double> partial_Z(static_cast<size_t>(nthreads), 0.0);

    parallel_for_range(0, n, nthreads, [&](int64_t s, int64_t e, int tid) {
        double z_acc = 0.0;
        for (int64_t i = s; i < e; i++) {
            double yi_x = Y[2 * i];
            double yi_y = Y[2 * i + 1];
            double frx = 0.0, fry = 0.0, zi = 0.0;

            int stack_l[128];
            int64_t stack_c[128];
            int top = 0;

            stack_l[top] = 0;
            stack_c[top] = 0;
            top++;

            while (top > 0) {
                top--;
                int l = stack_l[top];
                int64_t c = stack_c[top];

                int64_t N = cnt[static_cast<size_t>(l)][static_cast<size_t>(c)];
                if (N == 0) continue;

                double cxm = sx[static_cast<size_t>(l)][static_cast<size_t>(c)] / static_cast<double>(N);
                double cym = sy[static_cast<size_t>(l)][static_cast<size_t>(c)] / static_cast<double>(N);
                double dx = yi_x - cxm;
                double dy = yi_y - cym;
                double d2 = dx * dx + dy * dy;
                double d = std::sqrt(d2);

                if (r_level[static_cast<size_t>(l)] < theta * d) {
                    double q = 1.0 / (1.0 + d2);
                    zi += static_cast<double>(N) * q;
                    frx += static_cast<double>(N) * q * q * dx;
                    fry += static_cast<double>(N) * q * q * dy;
                } else if (l == L) {
                    for (int64_t t = start[static_cast<size_t>(c)]; t < start[static_cast<size_t>(c + 1)]; t++) {
                        int64_t j = order[static_cast<size_t>(t)];
                        if (j == i) continue;
                        double pdx = yi_x - Y[2 * j];
                        double pdy = yi_y - Y[2 * j + 1];
                        double pd2 = pdx * pdx + pdy * pdy;
                        double q = 1.0 / (1.0 + pd2);
                        zi += q;
                        frx += q * q * pdx;
                        fry += q * q * pdy;
                    }
                } else {
                    int64_t m = static_cast<int64_t>(1) << l;
                    int64_t mc = 2 * m;
                    int64_t cy = c / m;
                    int64_t cx = c % m;
                    for (int64_t dy_c = 0; dy_c < 2; dy_c++) {
                        for (int64_t dx_c = 0; dx_c < 2; dx_c++) {
                            int64_t child = (2 * cy + dy_c) * mc + (2 * cx + dx_c);
                            if (cnt[static_cast<size_t>(l + 1)][static_cast<size_t>(child)] > 0) {
                                stack_l[top] = l + 1;
                                stack_c[top] = child;
                                top++;
                            }
                        }
                    }
                }
            }

            Frep[2 * i] = frx;
            Frep[2 * i + 1] = fry;
            z_acc += zi;
        }
        partial_Z[static_cast<size_t>(tid)] = z_acc;
    });

    double Z = 0.0;
    for (int t = 0; t < nthreads; t++) {
        Z += partial_Z[static_cast<size_t>(t)];
    }

    parallel_for_range(0, 2 * n, nthreads, [&](int64_t s, int64_t e, int) {
        for (int64_t k = s; k < e; k++) {
            Frep[k] /= Z;
        }
    });

    return Z;
}

static void assemble(int64_t n, const std::vector<double> &Fattr,
                     const std::vector<double> &Frep, std::vector<double> &grad,
                     int nthreads) {
    parallel_for_range(0, 2 * n, nthreads, [&](int64_t s, int64_t e, int) {
        for (int64_t k = s; k < e; k++) {
            grad[k] = 4.0 * (Fattr[k] - Frep[k]);
        }
    });
}

static bool save_array(const char *path, const double *a, int64_t len) {
    FILE *f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s for writing\n", path);
        return false;
    }
    size_t written = std::fwrite(a, sizeof(double), static_cast<size_t>(len), f);
    std::fclose(f);
    return written == static_cast<size_t>(len);
}

int main(int argc, char **argv) {
    int L = (argc >= 3) ? std::atoi(argv[2]) : 7;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <base> [L]\n", argv[0]);
        return 1;
    }

    int nthreads = get_num_threads();
    graph_t W;
    state_t S;
    ref_t R;
    if (read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R)) {
        std::fprintf(stderr, "cannot read data for %s\n", argv[1]);
        return 1;
    }

    std::vector<double> beta(static_cast<size_t>(W.n), 0.0);
    double t0 = now();
    parallel_for_range(0, W.n, nthreads, [&](int64_t s, int64_t e, int) {
        for (int64_t i = s; i < e; i++) {
            beta[static_cast<size_t>(i)] = find_beta(W, i, S.u);
        }
    });
    double t1 = now();
    std::printf("beta time: %g s\n", t1 - t0);

    std::vector<double> pc(static_cast<size_t>(W.nnz), 0.0);
    parallel_for_range(0, W.n, nthreads, [&](int64_t s, int64_t e, int) {
        for (int64_t i = s; i < e; i++) {
            row_probs(W, i, beta[static_cast<size_t>(i)], pc);
        }
    });

    std::vector<double> P(static_cast<size_t>(W.nnz), 0.0);
    parallel_for_range(0, W.n, nthreads, [&](int64_t s, int64_t e, int) {
        for (int64_t i = s; i < e; i++) {
            for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
                int64_t j = W.row[k];
                int64_t k2 = find_pos(W, j, i);
                P[static_cast<size_t>(k)] = (pc[static_cast<size_t>(k)] + pc[static_cast<size_t>(k2)]) / (2.0 * W.n);
            }
        }
    });

    std::vector<double> Fattr(static_cast<size_t>(2 * W.n), 0.0);
    double t2 = now();
    attraction(W, P, S.Y0, Fattr, nthreads);
    double t3 = now();
    std::printf("attraction time: %g s\n", t3 - t2);

    int64_t m = static_cast<int64_t>(1) << L;
    std::vector<int64_t> leaf(static_cast<size_t>(W.n), 0);
    double side = leaf_indices(W.n, S.Y0, L, leaf);

    std::vector<int64_t> start, order;
    counting_sort(W.n, m * m, leaf, start, order);

    std::vector<std::vector<int64_t>> cnt;
    std::vector<std::vector<double>> sx, sy;
    double t6 = now();
    centers_of_mass(W.n, S.Y0, L, start, order, cnt, sx, sy, nthreads);
    double t7 = now();
    std::printf("centers of mass time: %g s\n", t7 - t6);

    std::vector<double> Frep_bh(static_cast<size_t>(2 * W.n), 0.0);
    double t8 = now();
    double Z_bh = repulsion_bh(W.n, S.Y0, L, side, S.theta, start, order, cnt, sx, sy, Frep_bh, nthreads);
    double t9 = now();
    std::printf("BH repulsion time: %g s\n", t9 - t8);
    std::printf("Z_bh = %g, ref Z = %g, rel error = %g\n", Z_bh, R.Z, std::fabs(Z_bh - R.Z) / R.Z);

    double maxd_bh = 0.0, maxref_bh = 0.0;
    for (int64_t k = 0; k < 2 * W.n; k++) {
        double e = std::fabs(Frep_bh[static_cast<size_t>(k)] - R.Frep[k]);
        if (e > maxd_bh) maxd_bh = e;
        if (std::fabs(R.Frep[k]) > maxref_bh) maxref_bh = std::fabs(R.Frep[k]);
    }
    std::printf("Frep_bh rel error vs ref: %g\n", maxd_bh / maxref_bh);

    std::vector<double> grad(static_cast<size_t>(2 * W.n), 0.0);
    double t10 = now();
    assemble(W.n, Fattr, Frep_bh, grad, nthreads);
    double t11 = now();
    std::printf("assemble time: %g s\n", t11 - t10);

    const char *slash = std::strrchr(argv[1], '/');
    const char *name = slash ? slash + 1 : argv[1];
    char path[512];
    std::snprintf(path, sizeof(path), "results/%s_beta.bin", name);
    bool ok1 = save_array(path, beta.data(), W.n);
    std::snprintf(path, sizeof(path), "results/%s_Fattr.bin", name);
    bool ok2 = save_array(path, Fattr.data(), 2 * W.n);
    std::snprintf(path, sizeof(path), "results/%s_Frep.bin", name);
    bool ok3 = save_array(path, Frep_bh.data(), 2 * W.n);
    std::snprintf(path, sizeof(path), "results/%s_Z.bin", name);
    bool ok4 = save_array(path, &Z_bh, 1);
    std::printf("results saved: %s\n", (ok1 && ok2 && ok3 && ok4) ? "yes" : "no");

    free_graph(&W);
    return 0;
}

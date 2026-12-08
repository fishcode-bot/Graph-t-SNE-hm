#include <cilk/cilk.h>
#include <cilk/opadd_reducer.h>

#include <cstdio>
#include <chrono>
extern "C" {
#include "../starter/data.h"
}
#include <cmath>
#include <vector>
#include <cstdlib>
#include <cstring>

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}



static double entropy_row(const graph_t &W, int64_t i, double beta) {
   
    double wmax = 0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) {
        if (W.val[k] > wmax)
        wmax = W.val[k];
        
    }
        if (wmax<=0){
        return 0;
    }

    
    double s = 0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) {
       s = s + pow(W.val[k] / wmax , beta);
       
    }

    double H = 0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) {
       double p = pow( W.val[k] /wmax, beta) / s;
       if (p>0){
       H = H - p * log(p);
       }
    }
    return H;
}

static double find_beta(const graph_t &W, int64_t i, double u) {
    int64_t d = W.colptr[i+1] - W.colptr[i];

    if (u >= d)
    return 0;
    double wmin= W.val[W.colptr[i]];
    double wmax= wmin;
    
    for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) {
        if (W.val[k] > wmax)
        wmax = W.val[k];
        if (W.val[k] < wmin)
        wmin = W.val[k];
        
    }
    if (wmax == wmin) return 0;
    double target = log((double)(u < d ? u : d));
    double lo = 0, hi = 1;
    int count = 0;
    
    while (entropy_row(W, i, hi) > target && count < 100) {
    hi = hi * 2;
    count++;
}
    double beta = 0;
    for (int steps= 0; steps < 100; steps++){
    beta = (lo + hi)/2;
    double H = entropy_row (W, i, beta);
    if (fabs(H - target) < 1e-5) 
    break;
    if (H > target)
    lo = beta;
    else hi = beta;
    }
    return beta;
}

static void row_probs(const graph_t &W, int64_t i, double beta, std::vector<double> &pc) {
    int64_t a = W.colptr[i];
    int64_t b = W.colptr[i+1];
    int64_t d = b - a;

    if (beta == 0) {
       for (int64_t k = a; k < b; k++){
        pc[k]= 1.0/d;
       } 
        return;
    }
   double wmax = 0;
   double s = 0 ;
   for (int64_t k = a; k < b; k++) {
        if (W.val[k] > wmax)
        wmax = W.val[k];
     }
     for (int64_t k = a; k < b; k++){
s = s + pow(W.val[k]/wmax, beta);
    }
    for (int64_t k = a; k < b; k++){
    pc[k] = pow(W.val[k]/wmax, beta)/s ;
    }
}


static int64_t find_pos(const graph_t &W, int64_t j, int64_t i) {
    int64_t lo = W.colptr[j];
    int64_t hi = W.colptr[j+1];   
    while (lo < hi) {
        int64_t mid = (lo + hi) / 2;
        if (W.row[mid] < i)
        lo = mid + 1;
        else if (W.row[mid] > i)
        hi = mid;
        else 
        return mid;
    }
    return -1;   
}

static void attraction(const graph_t &W, const std::vector<double> &P,
                       const double *Y, std::vector<double> &Fattr) {
 
cilk_for (int64_t i = 0; i < W.n; i++) {
        double fx = 0, fy = 0;
        for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) {
            int64_t j = W.row[k];
            double dx = Y[2*i]   - Y[2*j];
            double dy = Y[2*i+1] - Y[2*j+1];
            double d2 = dx*dx + dy*dy;
            double q  = P[k] / (1.0 + d2);
            fx += q * dx;  
            fy += q * dy;
        }
        Fattr[2*i]   = fx;
        Fattr[2*i+1] = fy;
    }
}

static double repulsion_exact(int64_t n, const double *Y, std::vector<double> &Frep) {
    
    std::vector<double> zi_arr(n);
    
    cilk_for (int64_t i = 0; i < n; i++) {
        double fx = 0, fy = 0, zi=0;
        for (int64_t j = 0; j < n; j++) {
            if (j == i) continue;
            double dx = Y[2*i]   - Y[2*j];
            double dy = Y[2*i+1] - Y[2*j+1];
            double d2 = dx*dx + dy*dy;
            double q  = 1.0 / (1.0 + d2);
            zi  += q;
            fx += q * q * dx;
            fy += q * q * dy;
        }
        Frep[2*i]   = fx;   
        Frep[2*i+1] = fy;
        zi_arr[i] = zi;
    }
    double Z = 0.0;
    for (int64_t i = 0; i < n; i++) {
        Z += zi_arr[i];
    }
    
    cilk_for (int64_t i = 0; i< 2*n; i++){
        
        Frep[i] /= Z;
    }
   
    return Z;
}

static double leaf_indices(int64_t n, const double *Y, int L, std::vector<int64_t> &leaf){
    double xmin = Y[0], xmax = xmin;
    double ymin = Y[1], ymax = ymin;
   
   
    for (int64_t i = 0; i < n; i++) {
    double x = Y[2*i], y = Y[2*i+1];
    if (x> xmax) xmax = x;
    if (x < xmin) xmin = x;
    if (y > ymax) ymax= y;
    if(y < ymin) ymin= y;

    }

    double wx = xmax - xmin;
    double wy= ymax - ymin;
    double side= 0;
    if (wy> wx) side = wy;
    else if (wx> wy) side = wx;
    else side = wx;

    int64_t m = (int64_t)1 << L;   
       
    cilk_for (int64_t i = 0; i < n; i++) {
    int64_t cx = (int64_t)((Y[2*i]   - xmin) / side * m);
    int64_t cy = (int64_t)((Y[2*i+1] - ymin) / side * m);
    if (cx > m-1) cx = m-1 ;
    if (cy > m-1) cy = m-1;
    leaf[i] = cy * m + cx;
    }
    return side;
}


static void counting_sort(int64_t n, int64_t nleaves,
                          const std::vector<int64_t> &leaf,
                          std::vector<int64_t> &start,
                          std::vector<int64_t> &order) {
    
    cilk_for (int64_t i= 0; i< n ; i++){
        __atomic_fetch_add(&start[leaf[i] + 1], 1, __ATOMIC_RELAXED);
        
        }
    for (int64_t c= 0; c<nleaves ; c++){
        start[c+1] += start[c];
    }
    std::vector<int64_t> pos(start);        
    for (int64_t i = 0; i < n; i++) {
    order[pos[leaf[i]]++] = i;
    }
    

}

static void centers_of_mass(int64_t n, const double *Y, int L,
                            const std::vector<int64_t> &start,
                            const std::vector<int64_t> &order,
                            std::vector<std::vector<int64_t>> &cnt,
                            std::vector<std::vector<double>> &sx,
                            std::vector<std::vector<double>> &sy) {
    if (L < 0 || L > 15) {
        fprintf(stderr, "L out of range\n");
        return;
    }

    cnt.assign(L + 1, {});
    sx.assign(L + 1, {});
    sy.assign(L + 1, {});
    for (int l = 0; l <= L; l++) {
        int64_t cells = (int64_t)1 << (2 * l);
        cnt[l].assign(cells, 0);
        sx[l].assign(cells, 0.0);
        sy[l].assign(cells, 0.0);
    }

    int64_t mL = (int64_t)1 << (L & 15);
    int64_t nleaves = mL * mL;
    int64_t *cntL = cnt[L].data();
    double  *sxL  = sx[L].data();
    double  *syL  = sy[L].data();
    const int64_t *st  = start.data();
    const int64_t *ord = order.data();

    for (int64_t c = 0; c < nleaves; c++) {
        int64_t a = st[c], b = st[c + 1];
        for (int64_t t = a; t < b; t++) {
            int64_t i = ord[t];
            cntL[c] += 1;
            sxL[c]  += Y[2*i];
            syL[c]  += Y[2*i + 1];
        }
    }

    for (int l = L - 1; l >= 0; l--) {
        int64_t m = (int64_t)1 << (l & 15);
        cilk_for (int64_t cy = 0; cy < m; cy++) {
            for (int64_t cx = 0; cx < m; cx++) {
                int64_t g  = cy * m + cx;
                int64_t mc = 2 * m;
                for (int64_t dy = 0; dy < 2; dy++) {
                    for (int64_t dx = 0; dx < 2; dx++) {
                        int64_t child = (2 * cy + dy) * mc + (2 * cx + dx);
                        cnt[l][g] += cnt[l + 1][child];
                        sx[l][g]  += sx[l + 1][child];
                        sy[l][g]  += sy[l + 1][child];
                    }
                }
            }
        }
    }
}

static double repulsion_bh(int64_t n, const double *Y, int L, double side, double theta,
                           const std::vector<int64_t> &start,
                           const std::vector<int64_t> &order,
                           const std::vector<std::vector<int64_t>> &cnt,
                           const std::vector<std::vector<double>> &sx,
                           const std::vector<std::vector<double>> &sy,
                           std::vector<double> &Frep) {
    
    std::vector<double> r_level(L + 1);

    for (int l = 0; l <= L; l++) {
        double side_l = side / (double)((int64_t)1 << l);
        r_level[l] = side_l * sqrt(2.0);
    }
    
    std::vector<double> zi_arr(n);

   
    cilk_for (int64_t i = 0; i < n; i++) {
        double yi_x = Y[2*i];
        double yi_y = Y[2*i + 1];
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

            int64_t N = cnt[l][c];
            if (N == 0) continue; 

            double cxm = sx[l][c] / (double)N;
            double cym = sy[l][c] / (double)N;
            double dx = yi_x - cxm;
            double dy = yi_y - cym;
            double d2 = dx * dx + dy * dy;
            double d  = sqrt(d2);

            if (r_level[l] < theta * d) {
                double q = 1.0 / (1.0 + d2);
                zi  += (double)N * q;
                frx += (double)N * q * q * dx;
                fry += (double)N * q * q * dy;
            }
          
            else if (l == L) {
                for (int64_t t = start[c]; t < start[c + 1]; t++) {
                    int64_t j = order[t];
                    if (j == i) continue;
                    double pdx = yi_x - Y[2*j];
                    double pdy = yi_y - Y[2*j + 1];
                    double pd2 = pdx * pdx + pdy * pdy;
                    double q   = 1.0 / (1.0 + pd2);
                    zi  += q;
                    frx += q * q * pdx;
                    fry += q * q * pdy;
                }
            }
          
            else {
                int64_t m  = (int64_t)1 << l;
                int64_t mc = 2 * m;
                int64_t cy = c / m;
                int64_t cx = c % m;

                for (int64_t dy_c = 0; dy_c < 2; dy_c++) {
                    for (int64_t dx_c = 0; dx_c < 2; dx_c++) {
                        int64_t child = (2 * cy + dy_c) * mc + (2 * cx + dx_c);
                        if (cnt[l + 1][child] > 0) {
                            stack_l[top] = l + 1;
                            stack_c[top] = child;
                            top++;
                        }
                    }
                }
            }
        }

        Frep[2*i]     = frx;
        Frep[2*i + 1] = fry;
        zi_arr[i] = zi;
    }
    double Z = 0.0;
    for (int64_t i = 0; i < n; i++) {
        Z += zi_arr[i];
    }
    cilk_for (int64_t k = 0; k < 2 * n; k++) {
        Frep[k] /= Z;
    }

    return Z;
}


static void assemble(int64_t n, const std::vector<double> &Fattr,
                     const std::vector<double> &Frep, std::vector<double> &grad){
    
cilk_for (int64_t k =0; k< 2*n; k++ ){
        grad[k] = 4 * (Fattr[k] - Frep[k]);
    }
}

static bool save_array(const char *path, const double *a, int64_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s for writing\n", path);
        return false;
    }
    size_t written = fwrite(a, sizeof(double), (size_t)len, f);
    fclose(f);
    return written == (size_t)len;
}








int main(int argc, char **argv) {
    int L = (argc >= 3) ? atoi(argv[2]) : 7;
    if (argc < 2) { fprintf(stderr, "usage: %s <base>\n", argv[0]); return 1; }

    graph_t W; state_t S; ref_t R;
   
    if (read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R)) {
    fprintf(stderr, "cannot read data for %s\n", argv[1]);
    return 1;
}
   
    int64_t dmin = W.n, dmax = 0;
for (int64_t i = 0; i < W.n; i++) {
    int64_t d = W.colptr[i+1] - W.colptr[i];
    if (d < dmin) dmin = d;
    if (d > dmax) dmax = d;
}
       
    
   printf("%s: n = %lld, nnz = %lld\n", argv[1], (long long)W.n, (long long)W.nnz);
   printf("u = %g, theta = %g\n", S.u, S.theta);
   printf("degree: min = %lld, max = %lld\n", (long long)dmin, (long long)dmax);
   printf("ref Z = %g\n", R.Z);
   printf("point 0: (%g, %g)\n", S.Y0[0], S.Y0[1]);
   printf("point 1: (%g, %g)\n", S.Y0[2], S.Y0[3]);
    

   

    int64_t d0 = W.colptr[1] - W.colptr[0];
    printf("H(beta=0) = %g, log(d) = %g\n", entropy_row(W, 0, 0.0), log((double)d0));
    printf("H(beta=1) = %g\n", entropy_row(W, 0, 1.0));
    printf("H(beta=5) = %g\n", entropy_row(W, 0, 5.0));
    
std::vector<double> beta(W.n);

double t0 = now();

cilk_for (int64_t i = 0; i < W.n; i++) {
    beta[i] = find_beta(W, i, S.u);
}
double t1 = now();
printf("beta time: %g s\n", t1 - t0);

double maxerr = 0;
for (int64_t i = 0; i < W.n; i++) {
    double e = fabs(beta[i] - R.beta[i]);
    if ( e > maxerr) maxerr = e;
    
}
printf("max beta error: %g\n", maxerr);
    
std::vector<double> pc(W.nnz);

cilk_for (int64_t i = 0; i < W.n; i++) {
    row_probs(W, i, beta[i], pc);
}  
    
double maxdev = 0;
for (int64_t i = 0; i < W.n; i++) {
    double sum = 0;
    for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) 
    sum += pc[k];
    double dev = fabs(sum - 1.0);
    if (dev > maxdev) 
    maxdev = dev;
   
}
printf("max row-sum deviation: %g\n", maxdev);   
    
bool sorted = true;
for (int64_t i = 0; i < W.n; i++)
    for (int64_t k = W.colptr[i] + 1; k < W.colptr[i+1]; k++)
        if (W.row[k] < W.row[k-1]) sorted = false;
printf("rows sorted: %s\n", sorted ? "yes" : "no"); 
    
std::vector<double> P(W.nnz);

cilk_for (int64_t i = 0; i < W.n; i++) {
    for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) {
        int64_t j = W.row[k];
        int64_t k2 = find_pos(W, j, i);
        P[k] = (pc[k] + pc[k2]) / (2.0 * W.n);
    }
}
double total = 0;
for (int64_t k = 0; k < W.nnz; k++) total += P[k];
printf("sum of P = %.15g\n", total);

double maxasym = 0;
for (int64_t i = 0; i < W.n; i++) {
    for (int64_t k = W.colptr[i]; k < W.colptr[i+1]; k++) {
        int64_t k2 = find_pos(W, W.row[k], i);
        double a = fabs(P[k] - P[k2]);
        if (a > maxasym)
        maxasym = a;
    }
}
printf("max asymmetry: %g\n", maxasym);   

std::vector<double> Fattr(2 * W.n);
double t2 = now();
attraction(W, P, S.Y0, Fattr);
double t3 = now();
printf("attraction time: %g s\n", t3 - t2);

double maxd = 0, maxref = 0;
for (int64_t k = 0; k < 2 * W.n; k++) {
    double e = fabs(Fattr[k] - R.Fattr[k]);
    if (e > maxd) 
    maxd= e;
    
    if (fabs(R.Fattr[k]) > maxref)
    maxref = fabs(R.Fattr[k]);
    
    
}
printf("Fattr rel error: %g\n", maxd / maxref);

std::vector<double> Frep(2 * W.n);

double Z=0;
if (W.n < 50000){
double t4 = now();
Z = repulsion_exact(W.n, S.Y0, Frep);
double t5 = now();
printf("exact repulsion time: %g s\n", t5 - t4);
printf("Z = %g, ref Z = %g, rel error = %g\n", Z, R.Z, fabs(Z - R.Z) / R.Z);

double maxd2 = 0, maxref2 = 0;
for (int64_t k = 0; k < 2 * W.n; k++) {
        double f = fabs(Frep[k] - R.Frep[k]);
        if (f > maxd2) maxd2 = f;
        if (fabs(R.Frep[k]) > maxref2) maxref2 = fabs(R.Frep[k]);
    }
    printf("Frep rel error: %g\n", maxd2 / maxref2);
}

double maxd2 = 0, maxref2 = 0;
for (int64_t k = 0; k< 2* W.n; k++){
    double f= fabs(Frep[k] - R.Frep[k]);
    if ( f > maxd2) maxd2= f;

    if (fabs(R.Frep[k])> maxref2) maxref2 = fabs(R.Frep[k]);
}




std::vector<int64_t> leaf(W.n);
double side = leaf_indices(W.n, S.Y0, L, leaf);

int64_t m = (int64_t)1 << L;
bool ok = true;
std::vector<int> leafcnt(m * m, 0);
for (int64_t i = 0; i < W.n; i++) {
    if (leaf[i] < 0 || leaf[i] >= m * m) ok = false;
    else leafcnt[leaf[i]]++;
}
int64_t occupied = 0;
for (int64_t c = 0; c < m * m; c++) if (leafcnt[c] > 0) occupied++;
printf("leaf indices valid: %s, occupied leaves: %lld of %lld\n",
       ok ? "yes" : "no", (long long)occupied, (long long)(m * m));

std::vector<int64_t> start(m * m + 1, 0), order(W.n);
counting_sort(W.n, m * m, leaf, start, order);

bool sort_ok = (start[m * m] == W.n);         
for (int64_t c = 0; c < m * m; c++) {
    for (int64_t t = start[c]; t < start[c+1]; t++) {
        if (leaf[order[t]] != c) sort_ok = false;   
    }
}
printf("counting sort ok: %s\n", sort_ok ? "yes" : "no");



std::vector<std::vector<int64_t>> cnt;
std::vector<std::vector<double>> sx, sy;

double t6 = now();
centers_of_mass(W.n, S.Y0, L, start, order, cnt, sx, sy);
double t7 = now();
printf("centers of mass time: %g s\n", t7 - t6);
double tx = 0, ty = 0;
for (int64_t i = 0; i < W.n; i++) { tx += S.Y0[2*i]; ty += S.Y0[2*i+1]; }
printf("root: N = %lld (n = %lld), sum x = %.10g vs %.10g, sum y = %.10g vs %.10g\n",
       (long long)cnt[0][0], (long long)W.n, sx[0][0], tx, sy[0][0], ty);

bool levels_ok = true;
for (int l = 0; l <= L; l++) {
    int64_t total = 0;
    for (int64_t c = 0; c < ((int64_t)1 << (2*l)); c++) total += cnt[l][c];
    if (total != W.n) levels_ok = false;
}
printf("levels ok: %s\n", levels_ok ? "yes" : "no");


std::vector<double> Frep_bh(2 * W.n);
double t8 = now();
double Z_bh = repulsion_bh(W.n, S.Y0, L, side, S.theta, start, order, cnt, sx, sy, Frep_bh);
double t9 = now();

printf("BH repulsion time: %g s\n", t9 - t8);
printf("Z_bh = %g, ref Z = %g, rel error = %g\n", Z_bh, R.Z, fabs(Z_bh - R.Z) / R.Z);

double maxd_bh = 0, maxref_bh = 0;
for (int64_t k = 0; k < 2 * W.n; k++) {
    double e = fabs(Frep_bh[k] - R.Frep[k]);
    if (e > maxd_bh) maxd_bh = e;
    if (fabs(R.Frep[k]) > maxref_bh) maxref_bh = fabs(R.Frep[k]);
}

printf("Frep_bh rel error vs ref: %g\n", maxd_bh / maxref_bh);
if (W.n < 50000){
printf("Z_bh vs exact Z: %g\n", fabs(Z_bh - Z) / Z);
}

std::vector<double> grad(2 * W.n);

double t10 = now();
assemble ( W.n, Fattr, Frep_bh, grad);
double t11 = now();
printf("assemble time: %g s\n", t11 - t10);


for (int64_t k = 0; k < 3; k++) {
    double expected = 4.0 * (Fattr[k] - Frep_bh[k]);
    printf("grad[%lld] = %g, expected = %g\n",
           (long long)k, grad[k], expected);
}


double maxdiff = 0;
for (int64_t k = 0; k < 2 * W.n; k++) {
    double e = fabs(grad[k] - 4.0 * (Fattr[k] - Frep_bh[k]));
    if (e > maxdiff){
        maxdiff= e;
    }
}
printf("assemble max diff: %g\n", maxdiff);

const char *slash = strrchr(argv[1], '/');
const char *name = slash ? slash + 1 : argv[1];

char path[512];
snprintf(path, sizeof(path), "results/%s_beta.bin", name);
bool ok1 = save_array(path, beta.data(), W.n);
snprintf(path, sizeof(path), "results/%s_Fattr.bin", name);
bool ok2 = save_array(path, Fattr.data(), 2 * W.n);
snprintf(path, sizeof(path), "results/%s_Frep.bin", name);
bool ok3 = save_array(path, Frep_bh.data(), 2 * W.n);
snprintf(path, sizeof(path), "results/%s_Z.bin", name);
bool ok4 = save_array(path, &Z_bh, 1);
printf("results saved: %s\n", (ok1 && ok2 && ok3 && ok4) ? "yes" : "no");

free_graph(&W);    



    return 0;
}

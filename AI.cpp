// ============================================================
//  Tiny Neural Network — learns to predict decimal answers
//  No floats compared with ==, no epsilon needed!
//  Predicts: digits 0-9 and '.' as tokens
//
//  Architecture:
//    Input  : problem parameters (normalized)
//    Hidden : 1 layer, tanh activation
//    Output : 11 classes (0-9 and '.')
//    Train  : stochastic gradient descent + cross-entropy loss
// ============================================================

#include <bits/stdc++.h>

using ll = long long;
using vd = std::vector<double>;
using vvd = std::vector<vd>;

// ── random helpers ──────────────────────────────────────────
std::mt19937 rng(42);
double rand_weight() {
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    return dist(rng);
}

// ── activation functions ────────────────────────────────────
double tanh_act(double x)  { return std::tanh(x); }
double tanh_d(double x)    { double t = std::tanh(x); return 1.0 - t*t; }

// softmax for output layer
vd softmax(const vd& z) {
    double mx = *std::max_element(z.begin(), z.end());
    vd out(z.size());
    double sum = 0;
    for (int i = 0; i < (int)z.size(); ++i) {
        out[i] = std::exp(z[i] - mx);
        sum += out[i];
    }
    for (auto& v : out) v /= sum;
    return out;
}

// ── token mapping ────────────────────────────────────────────
//  classes: 0-9 => tokens '0'-'9',  10 => '.'
const int NUM_CLASSES = 11;
char token_to_char(int t) { return t < 10 ? ('0' + t) : '.'; }
int  char_to_token(char c) { return c == '.' ? 10 : (c - '0'); }

// ── Neural Network ───────────────────────────────────────────
struct NN {
    int in_size, h_size, out_size;

    // weights & biases
    vvd W1, W2;   // W1[h][i], W2[o][h]
    vd  b1, b2;

    // Adam optimizer state
    vvd mW1, vW1, mW2, vW2;
    vd  mb1, vb1, mb2, vb2;
    int t_step = 0;  // Adam timestep

    NN(int in, int h, int out)
        : in_size(in), h_size(h), out_size(out),
          W1(h, vd(in)), W2(out, vd(h)),
          b1(h, 0), b2(out, 0),
          mW1(h, vd(in,0)), vW1(h, vd(in,0)),
          mW2(out, vd(h,0)), vW2(out, vd(h,0)),
          mb1(h,0), vb1(h,0), mb2(out,0), vb2(out,0)
    {
        for (auto& row : W1) for (auto& w : row) w = rand_weight();
        for (auto& row : W2) for (auto& w : row) w = rand_weight();
    }

    // forward pass — returns (hidden_activations, output_probabilities)
    std::pair<vd,vd> forward(const vd& x) {
        // hidden layer
        vd z1(h_size, 0);
        for (int h = 0; h < h_size; ++h) {
            z1[h] = b1[h];
            for (int i = 0; i < in_size; ++i)
                z1[h] += W1[h][i] * x[i];
        }
        vd a1(h_size);
        for (int h = 0; h < h_size; ++h) a1[h] = tanh_act(z1[h]);

        // output layer (logits)
        vd z2(out_size, 0);
        for (int o = 0; o < out_size; ++o) {
            z2[o] = b2[o];
            for (int h = 0; h < h_size; ++h)
                z2[o] += W2[o][h] * a1[h];
        }
        return {a1, softmax(z2)};
    }

    // train one sample — returns cross-entropy loss
    double train(const vd& x, int label, double lr = 0.001) {
        ++t_step;
        auto [a1, probs] = forward(x);

        // cross-entropy loss
        double loss = -std::log(probs[label] + 1e-9);

        // ── backprop ──────────────────────────────────────
        // dL/dz2
        vd dz2(out_size);
        for (int o = 0; o < out_size; ++o)
            dz2[o] = probs[o] - (o == label ? 1.0 : 0.0);

        // gradients W2, b2
        vvd gW2(out_size, vd(h_size));
        vd  gb2(out_size);
        for (int o = 0; o < out_size; ++o) {
            gb2[o] = dz2[o];
            for (int h = 0; h < h_size; ++h)
                gW2[o][h] = dz2[o] * a1[h];
        }

        // dL/da1
        vd da1(h_size, 0);
        for (int h = 0; h < h_size; ++h)
            for (int o = 0; o < out_size; ++o)
                da1[h] += W2[o][h] * dz2[o];

        // dL/dz1 (tanh derivative)
        vd dz1(h_size);
        for (int h = 0; h < h_size; ++h)
            dz1[h] = da1[h] * tanh_d(a1[h]);  // NOTE: reusing a1 as tanh output

        // gradients W1, b1
        vvd gW1(h_size, vd(in_size));
        vd  gb1(h_size);
        for (int h = 0; h < h_size; ++h) {
            gb1[h] = dz1[h];
            for (int i = 0; i < in_size; ++i)
                gW1[h][i] = dz1[h] * x[i];
        }

        // ── Adam update ───────────────────────────────────
        const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
        double bc1 = 1 - std::pow(beta1, t_step);
        double bc2 = 1 - std::pow(beta2, t_step);

        auto adam_update = [&](double& param, double& m, double& v, double g) {
            m = beta1*m + (1-beta1)*g;
            v = beta2*v + (1-beta2)*g*g;
            param -= lr * (m/bc1) / (std::sqrt(v/bc2) + eps);
        };

        for (int o = 0; o < out_size; ++o) {
            adam_update(b2[o], mb2[o], vb2[o], gb2[o]);
            for (int h = 0; h < h_size; ++h)
                adam_update(W2[o][h], mW2[o][h], vW2[o][h], gW2[o][h]);
        }
        for (int h = 0; h < h_size; ++h) {
            adam_update(b1[h], mb1[h], vb1[h], gb1[h]);
            for (int i = 0; i < in_size; ++i)
                adam_update(W1[h][i], mW1[h][i], vW1[h][i], gW1[h][i]);
        }

        return loss;
    }

    // predict single token
    int predict(const vd& x) {
        auto [_, probs] = forward(x);
        return std::max_element(probs.begin(), probs.end()) - probs.begin();
    }

    // predict full string (sequence, positional encoding)
    std::string predict_string(double a, double b, int max_len = 8) {
        std::string result;
        for (int pos = 0; pos < max_len; ++pos) {
            vd x = {a, b, (double)pos / max_len};
            int tok = predict(x);
            if (tok == 10 && result.find('.') != std::string::npos) break; // only one dot
            result += token_to_char(tok);
            if (pos >= 3 && result.find('.') != std::string::npos) break; // enough precision
        }
        return result;
    }
};

// ── Dataset generators ────────────────────────────────────────
// Each problem: given (a, b), predict digits of some formula
// We build a per-position dataset: input=(a,b,pos), label=digit at pos

struct Sample {
    vd   input;   // {a_norm, b_norm, pos_norm}
    int  label;   // token 0-10
};

// Problem 1 (easy): integer division, answer is always integer
// a / b where b divides a, answer has no '.'
std::vector<Sample> gen_integer_division(int count) {
    std::vector<Sample> samples;
    std::uniform_int_distribution<int> db(1, 9);
    for (int i = 0; i < count; ++i) {
        int b = db(rng);
        int a = b * (int)db(rng);  // guarantee divisible
        std::string ans = std::to_string(a / b);
        for (int pos = 0; pos < (int)ans.size(); ++pos) {
            samples.push_back({
                {a / 100.0, b / 10.0, pos / 8.0},
                char_to_token(ans[pos])
            });
        }
    }
    return samples;
}

// Problem 2 (medium): one decimal place, e.g. a/2 or a/4
std::vector<Sample> gen_one_decimal(int count) {
    std::vector<Sample> samples;
    std::uniform_int_distribution<int> da(1, 20);
    std::vector<int> denoms = {2, 4, 5};
    for (int i = 0; i < count; ++i) {
        int a = da(rng);
        int b = denoms[rng() % denoms.size()];
        // format to 1 decimal place
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(1) << (double)a / b;
        std::string ans = ss.str();
        for (int pos = 0; pos < (int)ans.size(); ++pos) {
            samples.push_back({
                {a / 20.0, b / 5.0, pos / 8.0},
                char_to_token(ans[pos])
            });
        }
    }
    return samples;
}

// Problem 3 (harder): two decimal places
std::vector<Sample> gen_two_decimal(int count) {
    std::vector<Sample> samples;
    std::uniform_int_distribution<int> da(1, 50);
    std::uniform_int_distribution<int> db(1, 8);
    for (int i = 0; i < count; ++i) {
        int a = da(rng);
        int b = db(rng);
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(2) << (double)a / b;
        std::string ans = ss.str();
        for (int pos = 0; pos < (int)ans.size(); ++pos) {
            samples.push_back({
                {a / 50.0, b / 8.0, pos / 8.0},
                char_to_token(ans[pos])
            });
        }
    }
    return samples;
}

// ── Training loop ─────────────────────────────────────────────
void train_epoch(NN& net, std::vector<Sample>& data, double lr) {
    std::shuffle(data.begin(), data.end(), rng);
    double total_loss = 0;
    int correct = 0;
    for (auto& s : data) {
        total_loss += net.train(s.input, s.label, lr);
        if (net.predict(s.input) == s.label) ++correct;
    }
    std::cout << "  loss=" << std::fixed << std::setprecision(4)
              << total_loss / data.size()
              << "  acc=" << std::setprecision(1)
              << 100.0 * correct / data.size() << "%\n";
}

// ── Main curriculum ───────────────────────────────────────────
int main() {
    std::cout << "=== Tiny Neural Network: Curriculum Learning ===\n\n";

    // Network: 3 inputs, 32 hidden, 11 outputs
    NN net(3, 32, 11);

    // ── Stage 1: Integer answers ──────────────────────────────
    std::cout << "Stage 1: Integer division (easy)\n";
    auto stage1 = gen_integer_division(2000);
    for (int ep = 0; ep < 20; ++ep) {
        std::cout << "  epoch " << ep+1 << " | ";
        train_epoch(net, stage1, 0.005);
    }

    // Quick test stage 1
    std::cout << "\n  Test: 6/3=? predicted=";
    std::cout << net.predict_string(6/100.0, 3/10.0) << "  (expect 2)\n";
    std::cout << "  Test: 8/2=? predicted=";
    std::cout << net.predict_string(8/100.0, 2/10.0) << "  (expect 4)\n\n";

    // ── Stage 2: One decimal ──────────────────────────────────
    std::cout << "Stage 2: One decimal place (medium)\n";
    auto stage2 = gen_one_decimal(2000);
    // mix with some stage1 to not forget (replay)
    auto mix = stage1;
    mix.insert(mix.end(), stage2.begin(), stage2.end());
    for (int ep = 0; ep < 20; ++ep) {
        std::cout << "  epoch " << ep+1 << " | ";
        train_epoch(net, mix, 0.003);
    }

    std::cout << "\n  Test: 5/2=? predicted=";
    std::cout << net.predict_string(5/20.0, 2/5.0) << "  (expect 2.5)\n";
    std::cout << "  Test: 3/4=? predicted=";
    std::cout << net.predict_string(3/20.0, 4/5.0) << "  (expect 0.8 or 0.75)\n\n";

    // ── Stage 3: Two decimals ─────────────────────────────────
    std::cout << "Stage 3: Two decimal places (harder)\n";
    auto stage3 = gen_two_decimal(3000);
    auto mix2 = mix;
    mix2.insert(mix2.end(), stage3.begin(), stage3.end());
    for (int ep = 0; ep < 30; ++ep) {
        std::cout << "  epoch " << ep+1 << " | ";
        train_epoch(net, mix2, 0.001);
    }

    // Final tests
    std::cout << "\n=== Final Tests ===\n";
    struct Test { double a, b; std::string expect; };
    std::vector<Test> tests = {
        {6,  3, "2"},
        {7,  2, "3.5"},
        {10, 4, "2.5"},
        {3,  8, "0.38"},
        {22, 7, "3.14"},
    };
    for (auto& t : tests) {
        std::string pred = net.predict_string(t.a/50.0, t.b/8.0);
        std::cout << "  " << (int)t.a << "/" << (int)t.b
                  << " => predicted: " << pred
                  << "  (expect ~" << t.expect << ")\n";
    }

    std::cout << "\nDone! No floats were compared with == :)\n";
    return 0;
}
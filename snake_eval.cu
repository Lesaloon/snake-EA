// One warp plays one 10x10 game. Cell numbers follow Game.accessibles (x*10+y).
extern "C" __global__ void play(const double *genomes, const int *fruit_draws,
                                int games, int genome_size, int middle_layers,
                                int passes, int residual, int *scores) {
    const int lane = threadIdx.x;
    const int game = blockIdx.x % games;
    const double *weights = genomes + (blockIdx.x / games) * genome_size;
    const int *draws = fruit_draws + game * 96;
    __shared__ int body[100], free_cells[100], occupied[100];
    __shared__ int head, length, fruit, direction, steps, done;
    __shared__ double state[24], next[24];

    if (lane == 0) {
        head = 3;
        length = 4;
        direction = 3;
        steps = done = 0;
        int free_count = 0;
        for (int i = 0; i < 100; ++i) {
            occupied[i] = i >= 15 && i <= 45 && i % 10 == 5;
            if (!occupied[i]) free_cells[free_count++] = i;
        }
        for (int i = 0; i < 4; ++i) body[i] = 15 + i*10;
        fruit = free_cells[draws[0]];
    }
    __syncwarp();
    while (!done) {
        if (lane == 0) {
            int cell = body[head], x = cell / 10, y = cell % 10;
            state[0] = y == 0 || occupied[cell-1];
            state[1] = y == 9 || occupied[cell+1];
            state[2] = x == 0 || occupied[cell-10];
            state[3] = x == 9 || occupied[cell+10];
            state[4] = (fruit % 10 < y) - (fruit % 10 > y);
            state[5] = (fruit / 10 > x) - (fruit / 10 < x);
            state[6] = direction;
            const int distances[] = {y, 9-y, x, 9-x};
            state[7] = distances[direction];
        }
        __syncwarp();
        int offset = 0;
        for (int layer = 0; layer < middle_layers + 2; ++layer) {
            int inputs = layer == 0 ? 8 : 24;
            int outputs = layer == middle_layers + 1 ? 4 : 24;
            int repeats = layer == 1 ? passes : 1;
            for (int pass = 0; pass < repeats; ++pass) {
                if (lane < outputs) {
                    double sum = 0;
                    for (int i = 0; i < inputs; ++i)
                        sum += state[i] * weights[offset + outputs + lane*inputs + i];
                    double activation = 1.0 / (1.0 + exp(-(sum + weights[offset+lane])));
                    next[lane] = residual && layer > 0 && layer <= middle_layers
                        ? state[lane] + 0.5*(activation - 0.5) : activation;
                }
                __syncwarp();
                if (lane < outputs) state[lane] = next[lane];
                __syncwarp();
            }
            offset += outputs * (inputs + 1);
        }
        if (lane == 0) {
            direction = 0;
            for (int i = 1; i < 4; ++i)
                if (state[i] > state[direction]) direction = i;
            int cell = body[head];
            const int delta[] = {-1, 1, -10, 10};
            int dest = cell + delta[direction];
            done = (direction == 0 && cell % 10 == 0) || (direction == 1 && cell % 10 == 9)
                || dest < 0 || dest >= 100 || occupied[dest];
            if (!done) {
                int count = 100 - length;
                int pos = 0;
                while (free_cells[pos] != dest) ++pos;
                for (; pos+1 < count; ++pos) free_cells[pos] = free_cells[pos+1];
                if (dest == fruit) {
                    steps = 0;
                    ++length;
                    done = length == 100;
                    if (!done) fruit = free_cells[draws[length-4]];
                } else {
                    done = ++steps > 100;
                    int tail = body[(head + 101 - length) % 100];
                    occupied[tail] = 0;
                    free_cells[count-1] = tail;
                }
                head = (head + 1) % 100;
                body[head] = dest;
                occupied[dest] = 1;
            }
        }
        __syncwarp();
    }
    if (lane == 0) scores[blockIdx.x] = 1000*(length-4) + steps;
}

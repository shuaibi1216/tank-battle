/*
 * Tabular Q-learning agent for Tank Battle.
 *
 * The same file is loaded by index.html in the browser and by the Node
 * tests.  It intentionally has no DOM dependency: the game supplies
 * discretised state features, while this module owns the Q table,
 * epsilon-greedy action selection, the Bellman update, persistence
 * (de)serialisation and a fast grid-world pre-training environment.
 */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.TankRL = api;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // 9 movement choices (stay + 8 directions) x fire / hold fire.
  var MOVE_VECTORS = [
    { x: 0, y: 0 },
    { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }, { x: -1, y: 1 },
    { x: -1, y: 0 }, { x: -1, y: -1 }, { x: 0, y: -1 }, { x: 1, y: -1 }
  ];
  var ACTION_COUNT = 18;

  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }

  function directionBin(dx, dy) {
    if (dx === 0 && dy === 0) return 0;
    var a = Math.atan2(dy, dx);
    if (a < 0) a += Math.PI * 2;
    return Math.round(a / (Math.PI / 4)) % 8;
  }

  /*
   * State features (all discretised before they reach the Q table):
   *   relDir      0..7  direction from agent to opponent
   *   distance    0..3  close / medium / far / very far
   *   los         0..1  line of sight to opponent
   *   threat      0..1  an opponent bullet is about to arrive
   *   wallNear    0..1  a wall is immediately next to the agent
   *   shotReady   0..1  ballistic solver currently has a firing solution
   * Total states: 8*4*2*2*2*2 = 512.  Keeping the table small is a
   * deliberate design choice: a course project must actually visit its
   * states often enough for Q values to converge, instead of spreading
   * experience over tens of thousands of near-unique states.
   */
  function encodeState(f) {
    return [
      clamp(f.relDir | 0, 0, 7),
      clamp(f.distance | 0, 0, 3),
      f.los ? 1 : 0,
      f.threat ? 1 : 0,
      f.wallNear ? 1 : 0,
      f.shotReady ? 1 : 0
    ].join('|');
  }

  function distanceBin(pxDistance) {
    if (pxDistance < 170) return 0;
    if (pxDistance < 330) return 1;
    if (pxDistance < 540) return 2;
    return 3;
  }

  function QLearningAgent(options) {
    options = options || {};
    this.alpha = options.alpha == null ? 0.18 : options.alpha;
    this.gamma = options.gamma == null ? 0.92 : options.gamma;
    this.epsilonStart = options.epsilonStart == null ? 0.35 : options.epsilonStart;
    this.epsilonEnd = options.epsilonEnd == null ? 0.04 : options.epsilonEnd;
    this.epsilonDecayEpisodes = options.epsilonDecayEpisodes || 900;
    this.q = new Map();
    this.episodes = 0;
    this.wins = 0;
    this.losses = 0;
    this.draws = 0;
    this.totalReward = 0;
    this.updates = 0;
    this.history = []; // {episode, reward, result, epsilon, states}
    this.rng = options.rng || Math.random;
  }

  QLearningAgent.prototype.epsilon = function () {
    var t = clamp(this.episodes / this.epsilonDecayEpisodes, 0, 1);
    return this.epsilonStart + (this.epsilonEnd - this.epsilonStart) * t;
  };

  QLearningAgent.prototype.row = function (state, create) {
    var row = this.q.get(state);
    if (!row && create) {
      row = new Array(ACTION_COUNT).fill(0);
      this.q.set(state, row);
    }
    return row || null;
  };

  QLearningAgent.prototype.bestAction = function (state) {
    var row = this.row(state, false);
    if (!row) return Math.floor(this.rng() * ACTION_COUNT);
    var best = -Infinity, ties = [];
    for (var i = 0; i < ACTION_COUNT; i++) {
      if (row[i] > best + 1e-12) { best = row[i]; ties = [i]; }
      else if (Math.abs(row[i] - best) <= 1e-12) ties.push(i);
    }
    return ties[Math.floor(this.rng() * ties.length)];
  };

  QLearningAgent.prototype.maxQ = function (state) {
    var row = this.row(state, false);
    if (!row) return 0;
    var best = -Infinity;
    for (var i = 0; i < ACTION_COUNT; i++) if (row[i] > best) best = row[i];
    return best;
  };

  QLearningAgent.prototype.choose = function (state, explore, epsilonOverride) {
    var eps = epsilonOverride == null ? this.epsilon() : epsilonOverride;
    if (explore && this.rng() < eps) return Math.floor(this.rng() * ACTION_COUNT);
    return this.bestAction(state);
  };

  // Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
  QLearningAgent.prototype.learn = function (state, action, reward, nextState, done) {
    if (state == null || action == null) return 0;
    var row = this.row(state, true);
    var target = reward + (done ? 0 : this.gamma * this.maxQ(nextState));
    var tdError = target - row[action];
    row[action] += this.alpha * tdError;
    this.updates++;
    return tdError;
  };

  QLearningAgent.prototype.finishEpisode = function (reward, result) {
    this.episodes++;
    this.totalReward += reward;
    if (result === 'win') this.wins++;
    else if (result === 'loss') this.losses++;
    else this.draws++;
    this.history.push({
      episode: this.episodes,
      reward: Math.round(reward * 100) / 100,
      result: result,
      epsilon: Math.round(this.epsilon() * 1000) / 1000,
      states: this.q.size
    });
    if (this.history.length > 240) this.history.splice(0, this.history.length - 240);
  };

  QLearningAgent.prototype.winRate = function (lastN) {
    var rows = lastN ? this.history.slice(-lastN) : this.history;
    if (!rows.length) return 0;
    var wins = 0;
    for (var i = 0; i < rows.length; i++) if (rows[i].result === 'win') wins++;
    return wins / rows.length;
  };

  QLearningAgent.prototype.averageReward = function (lastN) {
    var rows = lastN ? this.history.slice(-lastN) : this.history;
    if (!rows.length) return 0;
    var sum = 0;
    for (var i = 0; i < rows.length; i++) sum += rows[i].reward;
    return sum / rows.length;
  };

  QLearningAgent.prototype.serialize = function () {
    var q = {};
    this.q.forEach(function (row, state) {
      q[state] = row.map(function (v) { return Math.round(v * 10000) / 10000; });
    });
    return {
      version: 1,
      alpha: this.alpha, gamma: this.gamma,
      epsilonStart: this.epsilonStart, epsilonEnd: this.epsilonEnd,
      epsilonDecayEpisodes: this.epsilonDecayEpisodes,
      episodes: this.episodes, wins: this.wins, losses: this.losses,
      draws: this.draws, totalReward: this.totalReward, updates: this.updates,
      history: this.history.slice(-240), q: q
    };
  };

  QLearningAgent.prototype.load = function (data) {
    if (!data || data.version !== 1 || !data.q) return false;
    this.q = new Map();
    var self = this;
    Object.keys(data.q).forEach(function (state) {
      var row = data.q[state];
      if (Array.isArray(row) && row.length === ACTION_COUNT) {
        self.q.set(state, row.map(function (v) { return Number(v) || 0; }));
      }
    });
    this.episodes = data.episodes | 0;
    this.wins = data.wins | 0;
    this.losses = data.losses | 0;
    this.draws = data.draws | 0;
    this.totalReward = Number(data.totalReward) || 0;
    this.updates = data.updates | 0;
    this.history = Array.isArray(data.history) ? data.history.slice(-240) : [];
    return true;
  };

  QLearningAgent.prototype.reset = function () {
    this.q.clear();
    this.episodes = 0; this.wins = 0; this.losses = 0; this.draws = 0;
    this.totalReward = 0; this.updates = 0; this.history = [];
  };

  /*
   * Fast grid-world pre-training.  This is deliberately a simplified
   * version of the real arena (same 24x16 map, same state/action space,
   * same reward signs) so thousands of episodes run in well under a
   * second.  The learned Q table then transfers into the real game,
   * where training can continue against the scripted opponent or the
   * human player.  Shooting is probabilistic here: line of sight and
   * distance decide the hit chance, mirroring the real ballistic solver.
   */
  function makeGridEnv(mapRows, rng) {
    var rows = mapRows.length, cols = mapRows[0].length;
    function isWall(c, r) {
      return c < 0 || r < 0 || c >= cols || r >= rows || mapRows[r][c] === 1;
    }
    function los(a, b) {
      var steps = Math.max(Math.abs(b.c - a.c), Math.abs(b.r - a.r)) * 3;
      for (var i = 1; i < steps; i++) {
        var t = i / steps;
        var c = Math.round(a.c + (b.c - a.c) * t);
        var r = Math.round(a.r + (b.r - a.r) * t);
        if (isWall(c, r)) return false;
      }
      return true;
    }
    function randomCell() {
      for (var i = 0; i < 200; i++) {
        var c = 1 + Math.floor(rng() * (cols - 2));
        var r = 1 + Math.floor(rng() * (rows - 2));
        if (!isWall(c, r)) return { c: c, r: r };
      }
      return { c: 1, r: 1 };
    }
    return { isWall: isWall, los: los, randomCell: randomCell, cols: cols, rows: rows };
  }

  function abstractState(env, me, foe, threat) {
    var dx = foe.c - me.c, dy = foe.r - me.r;
    var distCells = Math.hypot(dx, dy);
    var mask = 0;
    if (env.isWall(me.c + 1, me.r)) mask |= 1;
    if (env.isWall(me.c, me.r + 1)) mask |= 2;
    if (env.isWall(me.c - 1, me.r)) mask |= 4;
    if (env.isWall(me.c, me.r - 1)) mask |= 8;
    return {
      key: encodeState({
        relDir: directionBin(dx, dy),
        distance: distanceBin(distCells * 40),
        los: env.los(me, foe),
        threat: threat ? 1 : 0,
        wallNear: mask !== 0,
        shotReady: env.los(me, foe) && me.cd <= 1
      }),
      distCells: distCells,
      los: env.los(me, foe)
    };
  }

  function runAbstractEpisode(agent, env, rng, explore, maxSteps) {
    var me = env.randomCell(); me.hp = 3; me.cd = 0;
    var foe = env.randomCell(); foe.hp = 3; foe.cd = 0;
    var guard = 0;
    while (Math.hypot(me.c - foe.c, me.r - foe.r) < 6 && guard++ < 30) foe = env.randomCell(), foe.hp = 3, foe.cd = 0;
    var total = 0, threat = env.los(me, foe) ? 1 : 0;
    maxSteps = maxSteps || 160;

    for (var step = 0; step < maxSteps; step++) {
      var before = abstractState(env, me, foe, threat);
      var action = agent.choose(before.key, explore);
      var move = MOVE_VECTORS[action % 9];
      var fire = action >= 9;
      var reward = -0.03; // small time penalty: finish fights, don't camp forever
      var incomingThreat = threat;
      threat = 0;

      if (move.x || move.y) {
        var nc = me.c + move.x, nr = me.r + move.y;
        if (!env.isWall(nc, nr) && !(nc === foe.c && nr === foe.r)) { me.c = nc; me.r = nr; }
        else reward -= 0.25; // bumped into a wall / opponent
      }
      me.cd = Math.max(0, me.cd - 1);
      foe.cd = Math.max(0, foe.cd - 1);

      var afterMove = abstractState(env, me, foe, 0);
      reward += clamp((before.distCells - afterMove.distCells) * 0.08, -0.12, 0.12);
      if (afterMove.los && !before.los) reward += 0.15;
      if (afterMove.los && afterMove.distCells >= 3 && afterMove.distCells <= 9) reward += 0.03;

      if (fire) {
        if (me.cd > 0) reward -= 0.2;
        else {
          me.cd = 5;
          reward -= 0.06; // ammunition / exposure cost
          if (afterMove.los) {
            var hitP = clamp(0.64 - afterMove.distCells * 0.04, 0.16, 0.56);
            if (rng() < hitP) { foe.hp--; reward += 10; }
            else reward -= 0.35;
          } else reward -= 0.6; // shooting a wall teaches nothing good
        }
      }

      // Scripted opponent: mostly closes distance, sometimes strafes,
      // shoots when it can see the agent.  It is a sparring partner,
      // not another learner, which keeps pre-training stable.
      var foeDirs = MOVE_VECTORS.slice(1);
      foeDirs.sort(function (a, b) {
        var da = Math.hypot(me.c - (foe.c + a.x), me.r - (foe.r + a.y));
        var db = Math.hypot(me.c - (foe.c + b.x), me.r - (foe.r + b.y));
        return da - db;
      });
      var foeMove = rng() < 0.72 ? foeDirs[0] : foeDirs[Math.floor(rng() * 4)];
      var fc = foe.c + foeMove.x, fr = foe.r + foeMove.y;
      if (!env.isWall(fc, fr) && !(fc === me.c && fr === me.r)) { foe.c = fc; foe.r = fr; }

      if (env.los(foe, me)) {
        if (foe.cd <= 0) {
          foe.cd = 4;
          var foeDist = Math.hypot(me.c - foe.c, me.r - foe.r) || 1;
          var foeHitP = clamp(0.74 - foeDist * 0.04, 0.22, 0.66);
          // Dodging is learnable: moving across the line of fire sharply
          // reduces the hit chance, staying still is punished, and
          // charging straight at the shooter only helps a little.
          var relX = (me.c - foe.c) / foeDist, relY = (me.r - foe.r) / foeDist;
          var radial = move.x * relX + move.y * relY;
          var lateral = Math.abs(move.x * -relY + move.y * relX);
          if (lateral > 0.55) foeHitP *= 0.32;
          else if (!move.x && !move.y) foeHitP *= 1.15;
          else if (radial > 0.55) foeHitP *= 0.78;
          if (incomingThreat && lateral > 0.55) reward += 0.35;
          if (rng() < foeHitP) { me.hp--; reward -= 10; }
        }
      }
      threat = env.los(foe, me) && foe.cd <= 1 ? 1 : 0;

      var done = me.hp <= 0 || foe.hp <= 0;
      var result = foe.hp <= 0 ? 'win' : (me.hp <= 0 ? 'loss' : null);
      if (result === 'win') reward += 30;
      if (result === 'loss') reward -= 30;
      var next = abstractState(env, me, foe, threat);
      if (explore) agent.learn(before.key, action, reward, next.key, done);
      total += reward;
      if (done) return { reward: total, result: result, steps: step + 1 };
    }
    if (explore) {
      // Timeout is a draw: still record it so epsilon decays honestly.
    }
    return { reward: total - 2, result: 'draw', steps: maxSteps };
  }

  function trainAbstract(agent, mapRows, episodes, rng) {
    rng = rng || Math.random;
    var env = makeGridEnv(mapRows, rng);
    var summary = { episodes: 0, wins: 0, losses: 0, draws: 0, reward: 0 };
    for (var i = 0; i < episodes; i++) {
      var out = runAbstractEpisode(agent, env, rng, true);
      agent.finishEpisode(out.reward, out.result);
      summary.episodes++;
      summary.reward += out.reward;
      if (out.result === 'win') summary.wins++;
      else if (out.result === 'loss') summary.losses++;
      else summary.draws++;
    }
    summary.winRate = summary.episodes ? summary.wins / summary.episodes : 0;
    summary.averageReward = summary.episodes ? summary.reward / summary.episodes : 0;
    return summary;
  }

  function evaluateAbstract(agent, mapRows, episodes, rng) {
    rng = rng || Math.random;
    var env = makeGridEnv(mapRows, rng);
    var wins = 0, losses = 0, draws = 0, reward = 0;
    for (var i = 0; i < episodes; i++) {
      var out = runAbstractEpisode(agent, env, rng, false);
      reward += out.reward;
      if (out.result === 'win') wins++;
      else if (out.result === 'loss') losses++;
      else draws++;
    }
    return {
      episodes: episodes, wins: wins, losses: losses, draws: draws,
      winRate: episodes ? wins / episodes : 0,
      averageReward: episodes ? reward / episodes : 0
    };
  }

  return {
    ACTION_COUNT: ACTION_COUNT,
    MOVE_VECTORS: MOVE_VECTORS,
    QLearningAgent: QLearningAgent,
    encodeState: encodeState,
    directionBin: directionBin,
    distanceBin: distanceBin,
    trainAbstract: trainAbstract,
    evaluateAbstract: evaluateAbstract
  };
});

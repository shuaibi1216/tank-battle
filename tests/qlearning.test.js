'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const RL = require('../rl-agent.js');

const TOP = [
  '########################',
  '#....#........#........#',
  '#....#........#........#',
  '#....#..##....#...##...#',
  '#.......##........##...#',
  '#......................#',
  '#..##..............##..#',
  '#..##..............##..#'
];
const grid = [];
for (let r = 0; r < 16; r++) {
  const src = r < 8 ? TOP[r] : TOP[15 - r].split('').reverse().join('');
  grid.push([...src].map((c) => (c === '#' ? 1 : 0)));
}
function seeded(seed) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

// Bellman update: Q starts at 0, alpha=0.5, reward=10, terminal => Q=5.
{
  const agent = new RL.QLearningAgent({ alpha: 0.5, gamma: 0.9, rng: seeded(1) });
  agent.learn('s', 3, 10, 'next', true);
  assert.equal(agent.q.get('s')[3], 5);
  agent.learn('s', 3, 10, 'next', true);
  assert.equal(agent.q.get('s')[3], 7.5);
}

// State encoding stays inside the documented discrete ranges.
{
  const key = RL.encodeState({
    relDir: 99, distance: -1, los: true, threat: 8,
    wallNear: true, shotReady: false
  });
  assert.equal(key, '7|0|1|1|1|0');
  assert.equal(RL.ACTION_COUNT, 18);
}

// Fast pre-training should improve independent greedy evaluation.
{
  const agent = new RL.QLearningAgent({ rng: seeded(42) });
  const before = RL.evaluateAbstract(agent, grid, 200, seeded(7));
  const summary = RL.trainAbstract(agent, grid, 1000, seeded(123));
  const after = RL.evaluateAbstract(agent, grid, 200, seeded(7));
  assert.equal(summary.episodes, 1000);
  assert.ok(agent.q.size > 100 && agent.q.size <= 512, `expected a compact populated Q table, got ${agent.q.size}`);
  assert.ok(after.winRate > before.winRate,
    `win rate should improve: ${before.winRate} -> ${after.winRate}`);
  assert.ok(after.averageReward > before.averageReward,
    `reward should improve: ${before.averageReward} -> ${after.averageReward}`);
  console.log('abstract eval:', {
    beforeWinRate: before.winRate,
    afterWinRate: after.winRate,
    beforeReward: Number(before.averageReward.toFixed(2)),
    afterReward: Number(after.averageReward.toFixed(2)),
    states: agent.q.size
  });

  // Persistence round-trip preserves the learned table and stats.
  const restored = new RL.QLearningAgent({ rng: seeded(9) });
  assert.equal(restored.load(JSON.parse(JSON.stringify(agent.serialize()))), true);
  assert.equal(restored.episodes, 1000);
  assert.equal(restored.q.size, agent.q.size);
}

// The page must load the RL module and expose training controls.
{
  const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.match(html, /<script src="rl-agent\.js"><\/script>/);
  assert.match(html, /id="pretrainBtn"/);
  assert.match(html, /id="trainBtn"/);
  assert.match(html, /function updateRLAI\(dt\)/);
  assert.match(html, /function updateClassicAI\(dt\)/);
}

console.log('qlearning tests passed');

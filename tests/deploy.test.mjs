// What pages.yml publishes (tools/checkout_tested.sh), in a throwaway repository with a stand-in
// for the gh command: the newest commit whose tests passed, with main's recorded results.

import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { chmod, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const SCRIPT = fileURLToPath(new URL('../tools/checkout_tested.sh', import.meta.url));

// main holds three commits: `good`, `newer` (a change to the page) and `recorded` (an ingestion
// job's commit of a result on top of it).
async function repository(t) {
  const root = await mkdtemp(join(tmpdir(), 'eiathome-deploy-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const work = join(root, 'work');
  await mkdir(join(work, 'web/data'), { recursive: true });
  await mkdir(join(root, 'bin'));
  await writeFile(join(root, 'bin/gh'), '#!/bin/sh\necho "$@" > "$GH_LOG"\nprintf "%s\\n" "$FAKE_TESTED"\n');
  await chmod(join(root, 'bin/gh'), 0o755);
  const git = (...args) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args], { cwd: work, encoding: 'utf8' }).trim();
  git('init', '--quiet', '-b', 'main');
  const commit = async (page, results) => {
    await writeFile(join(work, 'web/index.html'), page);
    await writeFile(join(work, 'web/data/community_results.json'), results);
    await writeFile(join(work, 'web/data/pilot_status.json'), '{}');
    git('add', '-A');
    git('commit', '--quiet', '-m', page);
    return git('rev-parse', 'HEAD');
  };
  const good = await commit('good page', 'no results');
  const newer = await commit('newer page', 'no results');
  const recorded = await commit('newer page', 'one result');
  const publish = async (tested, passed = '') => {
    git('checkout', '--quiet', '--force', 'main');
    const run = spawnSync('bash', [SCRIPT], {
      cwd: work,
      encoding: 'utf8',
      env: { ...process.env, PATH: `${join(root, 'bin')}:${process.env.PATH}`, GH_LOG: join(root, 'gh.log'), GITHUB_REPOSITORY: 'o/r', FAKE_TESTED: tested, PASSED: passed },
    });
    const read = (path) => readFile(join(work, path), 'utf8');
    return { ...run, page: await read('web/index.html'), results: await read('web/data/community_results.json'), query: await readFile(join(root, 'gh.log'), 'utf8') };
  };
  return { git, good, newer, recorded, publish };
}

test('a commit whose tests failed isn’t published, but results recorded since are', async (t) => {
  const { good, publish } = await repository(t);
  const run = await publish(good);
  assert.equal(run.status, 0, run.stderr);
  assert.equal(run.page, 'good page');
  assert.equal(run.results, 'one result');
  assert.match(run.query, /repos\/o\/r\/actions\/workflows\/tests\.yml\/runs\?branch=main&event=push&status=success/);
});

test('the commit whose tests just passed is published even if the list doesn’t show it yet, but never an older one', async (t) => {
  const { good, newer, publish } = await repository(t);
  assert.equal((await publish(good, newer)).page, 'newer page');
  assert.equal((await publish(newer, good)).page, 'newer page');
  assert.equal((await publish('', newer)).page, 'newer page');
});

test('nothing is published when no commit on main has passed', async (t) => {
  const { git, publish } = await repository(t);
  const none = await publish('');
  assert.equal(none.status, 1);
  assert.match(none.stderr, /No commit on main has passed the tests/);
  // A commit that passed but was since removed from main.
  git('checkout', '--quiet', '-b', 'gone', 'main~2');
  git('commit', '--quiet', '--allow-empty', '-m', 'gone');
  const gone = await publish(git('rev-parse', 'gone'));
  assert.equal(gone.status, 1);
  assert.match(gone.stderr, /isn't on main any more/);
});

test('the workflows that write the pilot’s ledger share a queue, and result cards don’t wait in it', async () => {
  const group = async (name) => {
    const text = await readFile(new URL(`../.github/workflows/${name}`, import.meta.url), 'utf8');
    return text.match(/^concurrency:.*\n {2}group: (.+)$/m)?.[1];
  };
  const [results, checkpoints, pilot] = await Promise.all(['ingest-results.yml', 'ingest-checkpoints.yml', 'pilot.yml'].map(group));
  assert.ok(results && checkpoints);
  assert.equal(pilot, checkpoints);
  assert.notEqual(results, checkpoints);
});

// Temporary live validation. Kept outside the production PR.
module.exports = async ({ github, context, core }) => {
  const assert = require('node:assert/strict');
  const fs = require('node:fs');
  const crypto = require('node:crypto');
  const branch = 'codex/ops-9592-live-validation';
  const repo = context.repo;
  const number = Number(process.env.FIXTURE_PR);
  assert.equal(context.ref, `refs/heads/${branch}`);
  assert.equal(repo.owner, 'ai-dynamo');
  assert.equal(repo.repo, 'dynamo');
  const digest = crypto.createHash('sha256').update(fs.readFileSync('.github/scripts/rerun-ci.js')).digest('hex');
  assert.equal(digest, '743007330309b6708c3fddfbdcb65f66e1ac8359aa56f609bd9a7884c678be33');
  const { data: pull } = await github.rest.pulls.get({ ...repo, pull_number: number });
  assert.equal(pull.state, 'open');
  assert.equal(pull.head.ref, branch);
  assert.equal(pull.head.repo.full_name, 'nv-tusharma/dynamo');
  assert.equal(pull.head.sha, context.sha);
  const { data: issue } = await github.rest.issues.get({ ...repo, issue_number: number });
  const { data: actor } = await github.rest.users.getByUsername({ username: context.actor });
  assert.equal(actor.id, 194136891);
  const runs = await github.paginate(github.rest.actions.listWorkflowRunsForRepo, {
    ...repo, head_sha: pull.head.sha, branch, event: 'pull_request', per_page: 100,
  });
  const failedRun = runs.find(run => run.path === '.github/workflows/pre-merge.yml');
  const successRun = runs.find(run => run.path === '.github/workflows/ci-retry-success.yml');
  for (const run of [failedRun, successRun]) {
    assert.ok(run);
    assert.equal(run.head_repository.id, pull.head.repo.id);
    assert.equal(run.head_sha, pull.head.sha);
    assert.equal(run.head_branch, branch);
    assert.deepEqual(run.pull_requests, []);
    assert.equal(run.status, 'completed');
    assert.equal(run.run_attempt, 1);
  }
  assert.equal(failedRun.conclusion, 'failure');
  assert.equal(successRun.conclusion, 'success');
  const jobsFor = run_id => github.paginate(github.rest.actions.listJobsForWorkflowRun, {
    ...repo, run_id, filter: 'latest', per_page: 100,
  });
  const beforeJobs = await jobsFor(failedRun.id);
  const beforeSuccessJobs = await jobsFor(successRun.id);
  const find = (jobs, name) => {
    const job = jobs.find(job => job.name === name);
    assert.ok(job, `Missing ${name}`);
    return job;
  };
  for (const name of ['rust-clippy', 'rust-tests']) assert.equal(find(beforeJobs, name).conclusion, 'failure');
  assert.equal(find(beforeJobs, 'dependent').conclusion, 'skipped');
  assert.equal(find(beforeJobs, 'independent').conclusion, 'success');
  const { data: command } = await github.rest.issues.createComment({ ...repo, issue_number: number,
    body: 'Temporary live validation: replay a maintainer retry against the reviewed handler. Only tiny fixture jobs are eligible.' });
  // issue_comment uses default-branch code. Replay its payload with the authenticated
  // dispatcher identity to exercise the reviewed handler before merge.
  const event = { repo, eventName: 'issue_comment', payload: { action: 'created', issue,
    comment: { ...command, body: '/rerun ci', user: actor } } };
  const baselineReplies = [];
  const baselineGithub = { ...github, rest: { ...github.rest,
    reactions: { ...github.rest.reactions, createForIssueComment: async () => ({ data: {} }) },
    issues: { ...github.rest.issues,
      createComment: async args => { baselineReplies.push(args.body); return { data: { id: 0 } }; },
      updateComment: async () => { throw Error('Unexpected baseline update'); },
    },
    actions: { ...github.rest.actions,
      reRunWorkflowFailedJobs: async () => { throw Error('Baseline unexpectedly selected a run'); },
    },
  } };
  await require('./rerun-ci-original.js')({ github: baselineGithub, context: event, core });
  assert.ok(baselineReplies.some(body => body.includes('No matching CI runs')));
  const rerun = require('./rerun-ci.js');
  await rerun({ github, context: event, core });
  // The same event must not submit another retry.
  await rerun({ github, context: event, core });
  const deadline = Date.now() + 6 * 60 * 1000;
  let after;
  do {
    ({ data: after } = await github.rest.actions.getWorkflowRun({ ...repo, run_id: failedRun.id }));
    if (after.status === 'completed' && after.run_attempt === 2) break;
    await new Promise(resolve => setTimeout(resolve, 5000));
  } while (Date.now() < deadline);
  assert.equal(after.status, 'completed');
  assert.equal(after.run_attempt, 2);
  assert.equal(after.conclusion, 'success');
  const afterJobs = await jobsFor(failedRun.id);
  for (const name of ['rust-clippy', 'rust-tests', 'dependent']) {
    const job = find(afterJobs, name);
    assert.equal(job.conclusion, 'success');
    assert.equal(job.run_attempt, 2);
  }
  const execution = job => ({ started_at: job.started_at, completed_at: job.completed_at,
    runner_id: job.runner_id, steps: job.steps.map(step => ({ name: step.name,
      started_at: step.started_at, completed_at: step.completed_at, conclusion: step.conclusion })) });
  assert.deepEqual(execution(find(afterJobs, 'independent')), execution(find(beforeJobs, 'independent')));
  const { data: successAfter } = await github.rest.actions.getWorkflowRun({ ...repo, run_id: successRun.id });
  assert.equal(successAfter.run_attempt, 1);
  assert.equal(successAfter.conclusion, 'success');
  assert.deepEqual((await jobsFor(successRun.id)).map(execution), beforeSuccessJobs.map(execution));
  // A second command after completion must not retry a successful run.
  const { data: next } = await github.rest.issues.createComment({ ...repo, issue_number: number,
    body: 'Temporary live validation: verify that another command does not retry successful jobs.' });
  await rerun({ github, context: { ...event, payload: { ...event.payload,
    comment: { ...next, body: '/rerun ci', user: actor } } }, core });
  const { data: final } = await github.rest.actions.getWorkflowRun({ ...repo, run_id: failedRun.id });
  assert.equal(final.run_attempt, 2);
  assert.equal(final.status, 'completed');
  const evidence = { handlerSHA256: digest, fixturePR: pull.html_url,
    baseHandler: 'No matching CI runs', pullRequests: failedRun.pull_requests,
    sourceRepository: failedRun.head_repository.full_name,
    run: failedRun.html_url, beforeAttempt: 1, afterAttempt: final.run_attempt,
    conclusion: final.conclusion, failedJobsAndDependentsRetried: true,
    successfulJobExecutionPreserved: true, successfulWorkflowUntouched: true,
    duplicateEventAndLaterCommandNoExtraAttempt: true,
    limitation: 'Manual issue_comment payload replay. Automatic delivery uses default-branch code until merge.' };
  core.info(JSON.stringify(evidence, null, 2));
  await core.summary.addHeading('Live fork retry validation passed')
    .addCodeBlock(JSON.stringify(evidence, null, 2), 'json').write();
};

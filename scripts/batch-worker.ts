import { parentPort } from 'node:worker_threads';
import { runJob, type Job } from '../src/batch/run';

parentPort!.on('message', ({ job, keepTrail }: { job: Job; keepTrail: boolean }) => {
  const r = runJob(job, keepTrail);
  parentPort!.postMessage(r, r.trail ? [r.trail.buffer as ArrayBuffer] : []);
});

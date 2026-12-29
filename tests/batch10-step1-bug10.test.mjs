import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';

const REPO = path.resolve(import.meta.dirname, '..');
const src = readFileSync(path.join(REPO, 'src', 'imageBackends.ts'), 'utf8').replace(/\r\n/g, '\n');

describe('Batch 10 Step 1 rona-core-image-hub regression (BUG-10)', () => {
  it('BUG-10: activeNativeSdCppJob assignment is immediately followed by try/finally that clears job and abort listener on early abort', () => {
    const assignToken = 'activeNativeSdCppJob = { rootBase, jobId, token };';
    const assignIdx = src.indexOf(assignToken);
    assert.ok(assignIdx > 0, 'activeNativeSdCppJob assignment must exist');

    const headSlice = src.slice(assignIdx, assignIdx + 800);
    const tryIdx = headSlice.indexOf('try {');
    const abortCheckIdx = headSlice.indexOf('if (params.signal.aborted)');
    assert.ok(tryIdx > 0, 'try block must start right after activeNativeSdCppJob assignment');
    assert.ok(abortCheckIdx > tryIdx, 'params.signal.aborted early-throw must be inside try block');

    const finallyIdx = src.indexOf('} finally {', assignIdx);
    assert.ok(finallyIdx > assignIdx);
    const finallySlice = src.slice(finallyIdx, finallyIdx + 350);
    assert.ok(
      finallySlice.includes('params.signal.removeEventListener(\'abort\', onAbortJob)'),
      'finally must clean up abort listener'
    );
    assert.ok(
      finallySlice.includes('if (activeNativeSdCppJob?.jobId === jobId)') &&
        finallySlice.includes('activeNativeSdCppJob = null;'),
      'finally must clear activeNativeSdCppJob even on early abort or failure'
    );
  });
});

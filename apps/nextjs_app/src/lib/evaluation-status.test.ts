/** Protect the distinction between retryable searches and results that need operator intervention. */
import { expect, test } from 'bun:test';
import { UNCONFIRMED_DICTIONARY } from './search-distance';
import {
    EVALUATION_MAX_ATTEMPTS,
    evaluationMessage,
    isEvaluationPending,
    isEvaluationUnfinished,
    type EvaluationProgress,
} from './evaluation-status';

test('a completed search with an unconfirmed dictionary stops polling and explains why retry cannot help', () => {
    const result: EvaluationProgress = { status: 'route_found', attempts: 1, stopReason: UNCONFIRMED_DICTIONARY };
    expect(isEvaluationPending(result)).toBe(false);
    expect(isEvaluationUnfinished(result)).toBe(false);
    expect(evaluationMessage(result)).toContain('Repeating analysis cannot confirm');
});

test('temporary failures can retry, while exhausted jobs and proofs do not poll', () => {
    expect(isEvaluationPending({ status: 'offline', attempts: 1, stopReason: null })).toBe(true);
    const exhausted: EvaluationProgress = { status: 'offline', attempts: EVALUATION_MAX_ATTEMPTS, stopReason: null };
    expect(isEvaluationPending(exhausted)).toBe(false);

    // Claiming the final attempt consumes its count before the network response arrives.
    expect(isEvaluationPending({ ...exhausted, leaseUntil: new Date(Date.now() + 60_000) })).toBe(true);
    expect(isEvaluationUnfinished(exhausted)).toBe(true);
    expect(isEvaluationPending({ status: 'exact', attempts: 1, stopReason: 'proved' })).toBe(false);
});

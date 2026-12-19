/** Expected dictionary lookup failure that is safe to show to a player. */
export class DictionaryRecordError extends Error {
    /**
     * Create a lookup failure whose message may be shown directly to a player.
     *
     * @param message - Public explanation of a missing word or unavailable selected
     * fields; do not include credentials or internal database diagnostics.
     */
    constructor(message: string) {
        super(message);
        this.name = 'DictionaryRecordError';
    }
}

/**
 * Recognize the expected dictionary lookup failures handled as public action data.
 *
 * @param error - Caught value that can be an Error or any other thrown value.
 * @returns Whether it is a DictionaryRecordError, narrowing its type on success.
 */
export function isDictionaryRecordError(error: unknown): error is DictionaryRecordError {
    return error instanceof DictionaryRecordError;
}

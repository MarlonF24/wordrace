import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

const FALSY_VALUES = new Set<unknown>([false, null, undefined, "", " ", "[]", "{}"]);

export function isFalsy(value: unknown): boolean {
    if (FALSY_VALUES.has(value)) return true;
    if (Array.isArray(value)) return value.length === 0;
    if (typeof value === "object" && value !== null) return Object.keys(value).length === 0;
    return !value;
}

/**
 * Assign a value while preserving the relationship between an object key and
 * the value type associated with that key.
 *
 * This helper is useful when iterating over correlated unions, where TypeScript
 * cannot safely retain that relationship through a direct indexed assignment.
 */
export function setCorrUnionField<O extends object, K extends keyof O>(obj: O, key: K, value: O[K]) {
    obj[key] = value;
}


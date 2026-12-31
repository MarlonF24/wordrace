import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { Slot } from "radix-ui"

import { cn } from "@/lib/utils"

const badgeVariants = cva(
  "inline-flex w-fit shrink-0 items-center justify-center gap-1 overflow-hidden rounded-full border-2 border-border px-2 py-0.5 text-xs font-bold text-foreground transition-all focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50 aria-invalid:border-destructive aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40 [&>svg]:pointer-events-none [&>svg]:size-3",
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground [a&]:hover:bg-primary/90",
        secondary:
          "bg-secondary text-secondary-foreground [a&]:hover:bg-secondary/90",
        // Pair the green surface with its contrast color wherever success is displayed.
        success: "bg-success text-success-foreground [a&]:hover:bg-success/90",
        destructive:
          "bg-destructive text-destructive-foreground focus-visible:ring-destructive/20 dark:bg-destructive/60 dark:focus-visible:ring-destructive/40 [a&]:hover:bg-destructive/90",
        outline:
          "bg-card text-card-foreground [a&]:hover:bg-accent [a&]:hover:text-accent-foreground",
        ghost: "[a&]:hover:bg-accent [a&]:hover:text-accent-foreground border-transparent",
        link: "text-primary underline-offset-4 [a&]:hover:underline border-none",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
)

/**
 * Render a compact status/value label with a selectable appearance.
 *
 * @param props - Native span props and the options below.
 * @param props.className - Classes merged with the badge's selected appearance.
 * @param props.variant - Appearance defined by badgeVariants; default is default.
 * @param props.asChild - Apply props/classes to one child through Radix Slot when
 * true; otherwise render a span. Children and other native span props are forwarded.
 */
function Badge({
  className,
  variant = "default",
  asChild = false,
  ...props
}: React.ComponentProps<"span"> &
  VariantProps<typeof badgeVariants> & { asChild?: boolean }) {
  const Comp = asChild ? Slot.Root : "span"

  return (
    <Comp
      data-slot="badge"
      data-variant={variant}
      className={cn(badgeVariants({ variant }), className)}
      {...props}
    />
  )
}

export { Badge, badgeVariants }

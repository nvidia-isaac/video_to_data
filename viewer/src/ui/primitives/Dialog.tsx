import React from 'react';
import {
  Dialog as UiDialog,
  DialogBackdrop as UiDialogBackdrop,
  DialogClose as UiDialogClose,
  DialogContent as UiDialogContent,
  DialogDescription as UiDialogDescription,
  DialogTitle as UiDialogTitle,
  DialogViewport as UiDialogViewport,
} from '@ui-sdk/react/dialog';
import { X } from 'lucide-react';

interface StudioDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description?: string;
  children: React.ReactNode;
  maxWidthClass?: string;
}

export function StudioDialog({
  open,
  onOpenChange,
  title,
  description,
  children,
  maxWidthClass = 'max-w-lg',
}: StudioDialogProps) {
  return (
    <UiDialog open={open} onOpenChange={(next) => onOpenChange(next)}>
      <UiDialogBackdrop className="fixed inset-0 z-50 bg-black/60 backdrop-blur-xs" />
      <UiDialogViewport className="fixed inset-0 z-50 flex items-center justify-center p-4">
        <UiDialogContent
          className={`w-full ${maxWidthClass} rounded-2xl bg-[#12161F] border border-white/[0.12] shadow-2xl overflow-hidden text-slate-100 outline-none`}
        >
          <div className="flex items-start justify-between gap-4 px-5 py-4 border-b border-white/[0.08]">
            <div>
              <UiDialogTitle className="text-sm font-semibold text-slate-100">
                {title}
              </UiDialogTitle>
              {description && (
                <UiDialogDescription className="text-xs text-slate-400 mt-0.5">
                  {description}
                </UiDialogDescription>
              )}
            </div>
            <UiDialogClose
              aria-label="Close"
              className="rounded-lg p-1 text-slate-400 hover:text-slate-100 hover:bg-white/[0.08] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </UiDialogClose>
          </div>
          <div className="p-4">{children}</div>
        </UiDialogContent>
      </UiDialogViewport>
    </UiDialog>
  );
}

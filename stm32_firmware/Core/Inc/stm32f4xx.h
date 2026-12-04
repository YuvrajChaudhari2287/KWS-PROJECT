#ifndef STM32F4XX_H_
#define STM32F4XX_H_

#include <stdint.h>

/* Memory Map Base Addresses */
#define PERIPH_BASE           (0x40000000U)
#define APB1PERIPH_BASE       (PERIPH_BASE)
#define AHB1PERIPH_BASE       (PERIPH_BASE + 0x00020000U)

/* Peripheral Base Addresses */
#define GPIOA_BASE            (AHB1PERIPH_BASE + 0x0000U)
#define GPIOC_BASE            (AHB1PERIPH_BASE + 0x0800U)
#define RCC_BASE              (AHB1PERIPH_BASE + 0x3800U)
#define USART2_BASE           (APB1PERIPH_BASE + 0x4400U)

/* GPIO Register Map */
typedef struct {
    volatile uint32_t MODER;    /* 0x00 */
    volatile uint32_t OTYPER;   /* 0x04 */
    volatile uint32_t OSPEEDR;  /* 0x08 */
    volatile uint32_t PUPDR;    /* 0x0C */
    volatile uint32_t IDR;      /* 0x10 */
    volatile uint32_t ODR;      /* 0x14 */
    volatile uint32_t BSRR;     /* 0x18 */
    volatile uint32_t LCKR;     /* 0x1C */
    volatile uint32_t AFR[2];   /* 0x20 - 0x24 */
} GPIO_TypeDef;

/* RCC Register Map */
typedef struct {
    volatile uint32_t CR;       /* 0x00 */
    volatile uint32_t PLLCFGR;  /* 0x04 */
    volatile uint32_t CFGR;     /* 0x08 */
    volatile uint32_t CIR;      /* 0x0C */
    volatile uint32_t AHB1RSTR; /* 0x10 */
    volatile uint32_t AHB2RSTR; /* 0x14 */
    volatile uint32_t AHB3RSTR; /* 0x18 */
    uint32_t RESERVED0;
    volatile uint32_t APB1RSTR; /* 0x20 */
    volatile uint32_t APB2RSTR; /* 0x24 */
    uint32_t RESERVED1[2];
    volatile uint32_t AHB1ENR;  /* 0x30 */
    volatile uint32_t AHB2ENR;  /* 0x34 */
    volatile uint32_t AHB3ENR;  /* 0x38 */
    uint32_t RESERVED2;
    volatile uint32_t APB1ENR;  /* 0x40 */
    volatile uint32_t APB2ENR;  /* 0x44 */
} RCC_TypeDef;

/* USART Register Map */
typedef struct {
    volatile uint32_t SR;       /* 0x00 */
    volatile uint32_t DR;       /* 0x04 */
    volatile uint32_t BRR;      /* 0x08 */
    volatile uint32_t CR1;      /* 0x0C */
    volatile uint32_t CR2;      /* 0x10 */
    volatile uint32_t CR3;      /* 0x14 */
    volatile uint32_t GTPR;     /* 0x18 */
} USART_TypeDef;

/* Peripheral Pointers */
#define GPIOA                 ((GPIO_TypeDef *) GPIOA_BASE)
#define GPIOC                 ((GPIO_TypeDef *) GPIOC_BASE)
#define RCC                   ((RCC_TypeDef *)  RCC_BASE)
#define USART2                ((USART_TypeDef *) USART2_BASE)

/* Bit Definitions */
#define RCC_AHB1ENR_GPIOAEN   (1U << 0)
#define RCC_AHB1ENR_GPIOCEN   (1U << 2)
#define RCC_APB1ENR_USART2EN  (1U << 17)

#define USART_SR_TXE          (1U << 7)
#define USART_CR1_RE          (1U << 2)
#define USART_CR1_TE          (1U << 3)
#define USART_CR1_UE          (1U << 13)

#endif /* STM32F4XX_H_ */

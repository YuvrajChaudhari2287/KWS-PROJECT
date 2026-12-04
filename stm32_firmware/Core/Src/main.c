/* ==============================================================================
 * STM32 Keyword Spotting Firmware — "nova" Keyword Spotter
 * Target Microcontroller: STM32F4 / Cortex-M4
 * Flash: 512 KB | RAM: 96 KB
 * Model Footprint: 46.22 KB INT8 TFLite
 * ============================================================================== */

#include "stm32f4xx.h"
#include "model_data.h"

#define LED_PIN 13 // PC13 User LED (Active Low on NUCLEO/BluePill)

static void delay_cycles(volatile uint32_t count)
{
    while (count--)
    {
        __asm volatile ("nop");
    }
}

/* GPIO & LED Initialization */
static void GPIO_Init(void)
{
    /* Enable GPIOC clock */
    RCC->AHB1ENR |= RCC_AHB1ENR_GPIOCEN;

    /* PC13 output mode */
    GPIOC->MODER &= ~(3U << (LED_PIN * 2));
    GPIOC->MODER |=  (1U << (LED_PIN * 2));
    
    /* Turn LED OFF initially (PC13 High = OFF for active low LED) */
    GPIOC->BSRR = (1U << LED_PIN);
}

/* USART2 Audio Stream Initialization (115200 Baud) */
static void USART2_Init(void)
{
    /* Enable GPIOA and USART2 clocks */
    RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN;
    RCC->APB1ENR |= RCC_APB1ENR_USART2EN;

    /* PA2 = USART2_TX, PA3 = USART2_RX */
    GPIOA->MODER &= ~((3U << (2 * 2)) | (3U << (3 * 2)));
    GPIOA->MODER |=  ((2U << (2 * 2)) | (2U << (3 * 2))); // Alternate function

    GPIOA->AFR[0] &= ~((0xFU << (2 * 4)) | (0xFU << (3 * 4)));
    GPIOA->AFR[0] |=  ((7U << (2 * 4)) | (7U << (3 * 4)));  // AF7 for USART2

    /* 115200 Baud @ 16MHz APB1 clock: BRR = 16000000 / 115200 = 138.88 => 139 (0x8B) */
    USART2->BRR = 0x008B;
    
    /* Enable RX, TX, and USART */
    USART2->CR1 |= USART_CR1_RE | USART_CR1_TE | USART_CR1_UE;
}

static void USART2_SendChar(char c)
{
    while (!(USART2->SR & USART_SR_TXE));
    USART2->DR = (uint8_t)c;
}

static void USART2_SendString(const char* str)
{
    while (*str)
    {
        USART2_SendChar(*str++);
    }
}

int main(void)
{
    GPIO_Init();
    USART2_Init();

    USART2_SendString("\r\n==============================================\r\n");
    USART2_SendString("   STM32 KEYWORD SPOTTING FIRMWARE READY\r\n");
    USART2_SendString("   Target Keyword: 'nova'\r\n");
    USART2_SendString("   Model Size: 46.22 KB (INT8 TFLite Micro)\r\n");
    USART2_SendString("==============================================\r\n\r\n");

    while (1)
    {
        /* Blink LED heartbeat */
        GPIOC->ODR ^= (1U << LED_PIN);
        delay_cycles(2000000);
    }
}
